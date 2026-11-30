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
                          ('Qwen/Qwen3-8B', 512), ('Qwen/Qwen3-8B', 4096),
                          ('Qwen/Qwen3-8B-FP8', 512), ('Qwen/Qwen3-8B-FP8', 4096)])
        batches = {c['model']: c['batch_sizes'] for c in cases}
        self.assertEqual(batches['Qwen/Qwen3-8B'], batches['Qwen/Qwen3-8B-FP8'])
        self.assertEqual(batches['Qwen/Qwen3-32B'], [64, 256])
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


FAKE_SMI = r"""#!/usr/bin/env python3
import json, os, sys
state_path = os.environ['FAKE_SMI_STATE']
state = json.load(open(state_path))
args = sys.argv[1:]
if '--help' in args:
    raise SystemExit(0)
if '-pl' in args:
    index = args[args.index('-i') + 1]
    state['gpus'][index]['limit'] = float(args[args.index('-pl') + 1])
    state['calls'].append([index, float(args[args.index('-pl') + 1])])
    json.dump(state, open(state_path, 'w'))
    raise SystemExit(0)
for index, gpu in sorted(state['gpus'].items()):
    enforced = gpu['limit'] if not gpu.get('stuck') else gpu['default']
    print(f"{index}, {gpu['limit']:.2f}, {enforced:.2f}, {gpu['min']:.2f}, {gpu['max']:.2f}, Enabled, "
          f"{gpu['default']:.2f}, {gpu['name']}")
"""


class PowerSweepExecutionTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        root = Path(self.tmp.name)
        self.repo, self.bin, self.storage = root / 'repo', root / 'bin', root / 'storage'
        for path in (self.repo / 'configs', self.bin, self.storage):
            path.mkdir(parents=True)
        (self.repo / 'power_sweep.sh').write_text((ROOT / 'power_sweep.sh').read_text())
        (self.repo / 'configs/power-sweep-8gpu.yaml').write_text('gpu_backend: nvidia\n')
        (self.repo / 'run_all.sh').write_text('#!/usr/bin/env bash\n'
                                              'echo "[INFO] Run folder: /runs/$BENCHMARK_POWER_LIMIT_LABEL"\n')
        (self.bin / 'nvidia-smi').write_text(FAKE_SMI)
        (self.bin / 'sudo').write_text('#!/usr/bin/env bash\n[[ "$1" == -n ]] && shift\nexec "$@"\n')
        for tool in ('nvidia-smi', 'sudo'):
            (self.bin / tool).chmod(0o755)
        self.state = root / 'state.json'
        self.write_state({'0': dict(name='NVIDIA GeForce RTX 5090', default=575.0, min=400.0, max=600.0),
                          '1': dict(name='NVIDIA GeForce RTX 4090', default=450.0, min=150.0, max=600.0)})

    def tearDown(self):
        self.tmp.cleanup()

    def write_state(self, gpus):
        for gpu in gpus.values():
            gpu.setdefault('limit', gpu['default'])
        self.state.write_text(json.dumps({'gpus': gpus, 'calls': []}))

    def sweep(self, *args):
        env = dict(os.environ, PATH=f"{self.bin}:{os.environ['PATH']}", FAKE_SMI_STATE=str(self.state),
                   BENCHMARK_STORAGE_ROOT=str(self.storage))
        return subprocess.run(['bash', str(self.repo / 'power_sweep.sh'), '--settle-s', '0', *args],
                              capture_output=True, text=True, env=env, check=False)

    def manifest(self):
        [path] = self.storage.glob('results/power_sweep_*/manifest.jsonl')
        return [json.loads(line) for line in path.read_text().splitlines()]

    def test_percent_sets_each_gpu_from_its_own_default_and_restores(self):
        result = self.sweep('--percent', '--limits', '100,80', '--no-shuffle', '--no-recheck')
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        rows = self.manifest()
        self.assertEqual([r['label'] for r in rows], ['100pct', '80pct'])
        self.assertEqual(rows[1]['per_gpu_watts'], {'0': 460, '1': 360})
        self.assertEqual(rows[1]['run_dir'], '/runs/80pct')
        state = json.loads(self.state.read_text())
        self.assertEqual([state['gpus'][i]['limit'] for i in ('0', '1')], [575.0, 450.0])

    def test_out_of_range_percent_aborts_before_changing_limits(self):
        result = self.sweep('--percent', '--limits', '100,60', '--no-shuffle')
        self.assertNotEqual(result.returncode, 0)
        self.assertIn('GPU 0 accepts 400.00-600.00 W', result.stderr + result.stdout)
        self.assertEqual(json.loads(self.state.read_text())['calls'], [])

    def test_watts_on_mixed_models_warns_and_unenforced_limit_is_skipped(self):
        gpus = json.loads(self.state.read_text())['gpus']
        gpus['1']['stuck'] = True
        self.write_state(gpus)
        result = self.sweep('--limits', '500', '--no-shuffle')
        self.assertNotEqual(result.returncode, 0)
        self.assertIn('Mixed GPU models', result.stdout)
        self.assertEqual(self.manifest()[0]['status'], 'limit_not_enforced')


class BottleneckClassTest(unittest.TestCase):
    def setUp(self):
        self.compare = load_module('compare_runs_bottleneck', 'compare_runs.py')

    def test_classification_rules(self):
        classify = self.compare.bottleneck_class
        self.assertEqual(classify('kernel_bench', {'case': 'gemm'}), 'compute')
        self.assertEqual(classify('kernel_bench', {'case': 'memory'}), 'memory')
        self.assertEqual(classify('llm_train', {'world_size': 1}), 'compute')
        self.assertEqual(classify('llm_train', {'world_size': 4}), 'interconnect')
        self.assertEqual(classify('llm_infer', {'tensor_parallel': 1, 'per_gpu_batch_size': 4,
                                                'prompt_len': 512}), 'memory')
        self.assertEqual(classify('llm_infer', {'tensor_parallel': 1, 'per_gpu_batch_size': 64,
                                                'prompt_len': 512}), 'compute')
        self.assertEqual(classify('llm_infer', {'tensor_parallel': 1, 'global_batch_size': 4,
                                                'prompt_len': 4096}), 'compute')
        self.assertEqual(classify('llm_infer', {'tensor_parallel': 4, 'global_batch_size': 256}), 'interconnect')
        self.assertEqual(classify('blender', {'mode': 'all'}), 'interconnect')
        self.assertEqual(classify('blender', {'mode': 'per_gpu'}), 'compute')
        self.assertEqual(classify('pearlhash', {}), 'compute')

    def make_run(self, label, limit, rows):
        return dict(label=label, run_dir=label, run_name=label, gpu_backend='nvidia', gpu_name='RTX 5090', max_gpu_count=8,
                    python='3.12', software_versions={}, meta={'enforced_power_limit_w': limit},
                    summary_rows=rows)

    def test_summary_reports_median_performance_change_per_class(self):
        gemm = dict(suite='kernel_bench', status='ok', case='gemm', size=8192, dtype='bfloat16', gpu_count=1,
                    summary_count=2, seed=1234, timing_method='t', work_convention='w', iterations=20,
                    min_duration_s=120, heads=8, head_dim=64)
        decode = dict(suite='llm_infer', status='ok', backend='transformers', model='m', dtype='float16',
                      multi_gpu_mode='single', per_gpu_batch_size=1, tensor_parallel=1, prompt_len=512,
                      output_len=128, gpu_count=1, summary_count=2)
        render = dict(suite='blender', status='ok', scene='s', mode='per_gpu', gpu_count=8, summary_count=2)
        base = self.make_run('600W', 600.0, [dict(gemm, throughput_mean=100.0), dict(decode, gen_tokens_per_s_mean=50.0),
                                       dict(render, time_s_mean=10.0)])
        capped = self.make_run('450W', 450.0, [dict(gemm, throughput_mean=90.0), dict(decode, gen_tokens_per_s_mean=50.0),
                                         dict(render, time_s_mean=12.5)])
        payload = self.compare.build_payload([base, capped], baseline='600W')
        summary = {(i['bottleneck'], i['run']): i for i in payload['bottleneck_summary']}
        compute = summary[('compute', '450W')]
        self.assertEqual(compute['groups'], 2)
        # gemm -10%; render 25% slower (lower is better) -> -25%; median -17.5%.
        self.assertAlmostEqual(compute['median_perf_change_pct'], -17.5)
        self.assertEqual(compute['power_limit_w'], 450.0)
        self.assertEqual(summary[('memory', '450W')]['median_perf_change_pct'], 0.0)
        self.assertNotIn(('compute', '600W'), summary)
        markdown = self.compare.render_markdown(payload)
        self.assertIn('## Performance by bottleneck class', markdown)
        self.assertIn('| compute | 450W | 450 | 2 | -17.5% |', markdown)
        self.assertIn('Bottleneck class: `compute`', markdown)


if __name__ == '__main__':
    unittest.main()
