"""Power-limit sweep support: steady-state knobs, telemetry reporting, sweep plan."""
import importlib.util
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'benchmarks'))


def load_module(name, relative):
    spec = importlib.util.spec_from_file_location(name, ROOT / relative)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class PowerSweepConfigTest(unittest.TestCase):
    config = ROOT / 'configs/power-sweep-8gpu.yaml'

    def validate(self, path):
        return subprocess.run([sys.executable, str(ROOT / 'validate_config.py'), '--config', str(path)],
                              capture_output=True, text=True, check=False)

    def test_power_sweep_config_is_valid(self):
        result = self.validate(self.config)
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_smoke_mode_removes_long_windows(self):
        from config_utils import write_effective_config
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory) / 'effective.yaml'
            write_effective_config(self.config, out, smoke_mode=True)
            cfg = yaml.safe_load(out.read_text())
            self.assertNotIn('duration_s', cfg['llm_train'])
            self.assertEqual((cfg['sd_infer']['warmup_s'], cfg['sd_infer']['min_duration_s']), (0, 0))
            self.assertEqual(cfg['measurement']['duration_s'], 2)
            self.assertEqual(cfg['blender']['min_render_s'], 0)
            self.assertEqual(cfg['blender']['modes'], ['single'])
            self.assertEqual(self.validate(out).returncode, 0)

    def test_invalid_new_keys_are_rejected(self):
        cfg = yaml.safe_load(self.config.read_text())
        cfg['blender']['modes'] = ['per_gpu', 'sideways']
        cfg['sd_infer']['min_duration_s'] = -1
        cfg['llm_train']['duration_s'] = 0
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'bad.yaml'
            path.write_text(yaml.safe_dump(cfg))
            result = self.validate(path)
        self.assertNotEqual(result.returncode, 0)
        for text in ('blender.modes', 'sd_infer.min_duration_s', 'llm_train.duration_s'):
            self.assertIn(text, result.stderr)

    def test_matrix_overrides_create_long_prompt_high_concurrency_cases(self):
        from inference_matrix import inference_cases
        cfg = yaml.safe_load(self.config.read_text())
        cases = [c for c in inference_cases(cfg, 8) if c['backend'] == 'vllm']
        self.assertEqual(sorted({(c['model'], c['prompt_len']) for c in cases}),
                         [('Qwen/Qwen3-32B', 512), ('Qwen/Qwen3-32B', 4096),
                          ('Qwen/Qwen3-8B', 512), ('Qwen/Qwen3-8B', 4096)])
        self.assertTrue(all(c['batch_sizes'] == [64, 256] for c in cases))
        self.assertTrue(all(c['max_model_len'] >= c['prompt_len'] + c['output_len'] for c in cases))

    def test_default_config_estimate_is_unchanged_by_new_knobs(self):
        cfg = yaml.safe_load((ROOT / 'config.yaml').read_text())
        self.assertEqual(cfg['measurement'], {'warmup_s': 5, 'duration_s': 30, 'power_interval_s': 0.25})
        self.assertNotIn('duration_s', cfg['llm_train'])
        self.assertNotIn('modes', cfg['blender'])


class TrainingLoopPlanTest(unittest.TestCase):
    def test_duration_mode_uses_minimum_steps(self):
        # llm_train imports torch at module load; test the pure helper by source extraction.
        source = (ROOT / 'benchmarks/llm_train.py').read_text()
        start = source.index('def loop_plan(cfg):')
        namespace = {}
        exec(source[start:source.index('def keep_going')], namespace)
        loop_plan = namespace['loop_plan']
        self.assertEqual(loop_plan({'steps': 100}), (1, 0.0, 100, None))
        self.assertEqual(loop_plan({'steps': 100, 'duration_s': 180, 'warmup_s': 60, 'warmup_steps': 5}),
                         (5, 60.0, 1, 180.0))
        self.assertEqual(loop_plan({'steps': 100, 'duration_s': 180, 'min_steps': 20})[2], 20)

    def test_pair_probe_drops_steady_state_windows(self):
        from select_gpu_pair import write_probe_config
        with tempfile.TemporaryDirectory() as directory:
            src, dst = Path(directory) / 'src.yaml', Path(directory) / 'dst.yaml'
            src.write_text(yaml.safe_dump({'llm_train': {'steps': 100, 'duration_s': 180, 'warmup_s': 60}}))
            write_probe_config(src, dst, 10)
            train = yaml.safe_load(dst.read_text())['llm_train']
        self.assertEqual(train['steps'], 10)
        self.assertNotIn('duration_s', train)
        self.assertNotIn('warmup_s', train)


class BlenderSustainedTest(unittest.TestCase):
    def setUp(self):
        self.module = load_module('blender_render_power', 'benchmarks/blender_render.py')

    def test_render_overrides(self):
        scene = SimpleNamespace(render=SimpleNamespace(resolution_percentage=50),
                                cycles=SimpleNamespace(samples=400))
        self.module.apply_render_overrides(scene, {'BLENDER_RESOLUTION_PERCENTAGE': '100',
                                                   'BLENDER_SAMPLES': '800'})
        self.assertEqual((scene.render.resolution_percentage, scene.cycles.samples), (100, 800))
        self.module.apply_render_overrides(scene, {})
        self.assertEqual(scene.render.resolution_percentage, 100)
        with self.assertRaises(ValueError):
            self.module.apply_render_overrides(scene, {'BLENDER_SAMPLES': '0'})

    def test_modes_default_and_validation(self):
        self.assertEqual(self.module.blender_modes({}), ['single', 'all'])
        self.assertEqual(self.module.blender_modes({'BLENDER_MODES': '["single", "per_gpu"]'}),
                         ['single', 'per_gpu'])
        self.assertEqual(self.module.blender_modes({'BLENDER_MODES': '["per_gpu"]',
                                                    'BENCHMARK_PROFILE': 'single_gpu_baseline'}), ['single'])
        with self.assertRaises(ValueError):
            self.module.blender_modes({'BLENDER_MODES': '["sideways"]'})

    def measurement(self, gpu, frames, per_frame, energy, start=0.0, end=120.0):
        return dict(status='ok', physical_gpu=gpu, render_settings_sha256='abc', samples=400,
                    frames_rendered=frames, frames_per_min=frames / (end - start) * 60,
                    render_time_s=per_frame, time_s=per_frame, measured_window_s=end - start,
                    device_ids=[f'dev{gpu}'],
                    device_names=['RTX 5090'], energy_j=energy, power_sampler_available=True,
                    energy_method='board_power_trapezoid_v1', power_device_ids=[f'GPU-{gpu}'],
                    power_started_s=start, power_ended_s=end, timing_method='blender_render_operator_sustained_v2')

    def test_per_gpu_rows_combine_throughput_and_energy(self):
        row = self.module.combine_per_gpu([self.measurement('0', 10, 12.0, 60000),
                                           self.measurement('1', 12, 10.0, 60000, end=122.0)])
        self.assertEqual(row['status'], 'ok')
        self.assertEqual(row['gpu_count'], 2)
        self.assertEqual(row['frames_rendered'], 22)
        self.assertAlmostEqual(row['render_time_s'], (120 + 120) / 22)
        self.assertAlmostEqual(row['time_s'], row['render_time_s'])
        self.assertEqual(row['measured_window_s'], 122.0)
        self.assertEqual(row['energy_j'], 120000)
        self.assertTrue(row['power_sampler_available'])

    def test_per_gpu_failure_or_mismatched_settings_fail_the_row(self):
        failed = self.module.combine_per_gpu([self.measurement('0', 10, 12.0, 1),
                                              dict(status='failed', physical_gpu='1', error='boom')])
        self.assertEqual(failed['status'], 'failed')
        self.assertIn('gpu1: boom', failed['error'])
        other = dict(self.measurement('1', 10, 12.0, 1), render_settings_sha256='def')
        self.assertEqual(self.module.combine_per_gpu([self.measurement('0', 10, 12.0, 1), other])['status'],
                         'failed')


class HarnessPowerTest(unittest.TestCase):
    def test_power_bound_does_not_split_groups(self):
        rows = [dict(suite='sd_infer', status='ok', hw='512x512', repeat_index=i, repeat_count=2,
                     images_per_sec=29.0 + i, power_bound=bound, power_limit_per_gpu_w=[450.0] * 8,
                     power_cap_utilization=0.9 + i / 100, sw_power_cap_fraction=0.8)
                for i, bound in ((1, True), (2, False))]
        with tempfile.TemporaryDirectory() as directory:
            results = Path(directory) / 'results'
            results.mkdir()
            (results / 'metrics.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in rows))
            subprocess.run([sys.executable, str(ROOT / 'harness.py')], cwd=directory, check=True,
                           capture_output=True)
            summary = json.loads((results / 'metrics_summary.json').read_text())
        self.assertEqual(len(summary), 1)
        self.assertEqual(summary[0]['power_bound_fraction'], 0.5)
        self.assertAlmostEqual(summary[0]['power_cap_utilization_mean'], 0.915)
        self.assertEqual(summary[0]['power_limit_per_gpu_w'], [450.0] * 8)


class CompareReportPowerTest(unittest.TestCase):
    def test_report_shows_power_limit_and_power_bound(self):
        compare = load_module('compare_runs_power', 'compare_runs.py')
        run = dict(label='450W', run_dir='x', gpu_backend='nvidia', gpu_name='RTX 5090', max_gpu_count=8,
                   python='3.12', software_versions={}, meta={'enforced_power_limit_w': 450.0},
                   summary_rows=[dict(suite='kernel_bench', status='ok', case='gemm', size=8192,
                                      dtype='bfloat16', gpu_count=1, summary_count=2, throughput_mean=1.0,
                                      mean_power_w_mean=449.0, power_limit_w_mean=450.0,
                                      power_cap_utilization_mean=0.998, sw_power_cap_fraction_mean=0.95,
                                      sm_clock_mhz_mean_mean=2300.0, gpu_temp_c_max_max=71.0,
                                      power_bound=True)])
        payload = compare.build_payload([run])
        self.assertEqual(payload['power_summary'][0]['power_bound'], True)
        markdown = compare.render_markdown(payload)
        self.assertIn('## Power-limit telemetry', markdown)
        self.assertIn('| 450W | kernel_bench |', markdown)
        self.assertIn('Power Limit (W)', markdown)


class PowerSweepScriptTest(unittest.TestCase):
    def run_sweep(self, *args):
        return subprocess.run(['bash', str(ROOT / 'power_sweep.sh'), *args, '--dry-run'],
                              capture_output=True, text=True, check=False)

    def plan(self, result):
        return json.loads(result.stdout.strip().splitlines()[-1])

    def test_seeded_shuffle_and_recheck(self):
        first = self.plan(self.run_sweep('--limits', '600,575,540,500,450', '--seed', '7'))
        again = self.plan(self.run_sweep('--limits', '600,575,540,500,450', '--seed', '7'))
        self.assertEqual(first['order'], again['order'])
        self.assertEqual(sorted(first['order'][:-1]), [450, 500, 540, 575, 600])
        self.assertEqual(first['order'][-1], first['order'][0])

    def test_fixed_order_without_recheck(self):
        plan = self.plan(self.run_sweep('--limits', '600,500', '--no-shuffle', '--no-recheck'))
        self.assertEqual(plan['order'], [600, 500])

    def test_rejects_bad_limits_and_misplaced_flags(self):
        self.assertNotEqual(self.run_sweep('--limits', '600,600').returncode, 0)
        self.assertNotEqual(self.run_sweep('--limits', 'abc').returncode, 0)
        self.assertNotEqual(subprocess.run(['bash', str(ROOT / 'power_sweep.sh'), '--limits', '500',
                                            '--dry-run', '--', '--config', 'x'],
                                           capture_output=True, check=False).returncode, 0)


if __name__ == '__main__':
    unittest.main()
