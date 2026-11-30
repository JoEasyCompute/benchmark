"""FP8 kernel and FP8 checkpoint coverage."""
import itertools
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
import llm_infer_vllm as vllm_bench  # noqa: E402
from inference_matrix import inference_cases  # noqa: E402
from suite_config import optional_jobs, validate_optional_suites  # noqa: E402


def kernel_jobs(cfg):
    return [(j['args'][j['args'].index('--case') + 1], j['args'][j['args'].index('--dtype') + 1])
            for j in optional_jobs(cfg) if j['suite'] == 'kernel_bench']


class Fp8KernelConfigTest(unittest.TestCase):
    def test_fp8_runs_gemm_only_alongside_other_precisions(self):
        cfg = {'kernel_bench': {'enabled': True, 'cases': ['gemm', 'memory'],
                                'dtypes': ['bfloat16', 'float8_e4m3fn']}}
        self.assertEqual(validate_optional_suites(cfg), [])
        self.assertEqual(kernel_jobs(cfg), [('gemm', 'bfloat16'), ('memory', 'bfloat16'),
                                            ('gemm', 'float8_e4m3fn')])

    def test_single_dtype_still_works(self):
        cfg = {'kernel_bench': {'enabled': True, 'cases': ['gemm'], 'dtype': 'float16'}}
        self.assertEqual(kernel_jobs(cfg), [('gemm', 'float16')])

    def test_fp8_is_rejected_outside_kernel_bench_and_duplicates_rejected(self):
        self.assertTrue(validate_optional_suites({'vision_infer': {'dtype': 'float8_e4m3fn'}}))
        self.assertTrue(validate_optional_suites({'kernel_bench': {'dtypes': ['bfloat16', 'bfloat16']}}))

    def test_both_configs_include_fp8_gemm(self):
        for path in ('config.yaml', 'configs/power-sweep-8gpu.yaml'):
            cfg = yaml.safe_load((ROOT / path).read_text())
            self.assertIn(('gemm', 'float8_e4m3fn'), kernel_jobs(cfg), path)


class Fp8KernelBenchTest(unittest.TestCase):
    def test_cli_accepts_fp8_and_records_skip_without_gpu(self):
        with tempfile.TemporaryDirectory() as directory:
            metrics = Path(directory) / 'metrics.jsonl'
            subprocess.run([sys.executable, str(ROOT / 'benchmarks/kernel_bench.py'), '--case', 'gemm',
                            '--dtype', 'float8_e4m3fn', '--size', '64', '--metrics-path', str(metrics)],
                           capture_output=True, text=True, check=False)
            row = yaml.safe_load(metrics.read_text())
        # Without torch/GPU here the row is skipped; on hardware it measures FP8 tensor cores.
        self.assertEqual(row['dtype'], 'float8_e4m3fn')
        self.assertIn(row['status'], ('skipped', 'ok'))


class Fp8CheckpointTest(unittest.TestCase):
    def test_matrix_passes_expected_quantization_to_vllm_cases(self):
        cfg = yaml.safe_load((ROOT / 'config.yaml').read_text())
        fp8 = [c for c in inference_cases(cfg, 8) if c['model'] == 'Qwen/Qwen3-8B-FP8']
        bf16 = [c for c in inference_cases(cfg, 8)
                if c['model'] == 'Qwen/Qwen3-8B' and c['tensor_parallel_sizes'] == [1]]
        self.assertEqual(len(fp8), 1)
        self.assertEqual(fp8[0]['expected_quantization'], 'fp8')
        self.assertEqual(fp8[0]['batch_sizes'], bf16[0]['batch_sizes'])
        self.assertEqual(fp8[0]['prompt_len'], bf16[0]['prompt_len'])
        self.assertNotIn('expected_quantization', bf16[0])

    def test_quantization_validation(self):
        cfg = yaml.safe_load((ROOT / 'config.yaml').read_text())
        cfg['llm_infer_matrix'].append({'model': 'x/y', 'tensor_parallel_sizes': [1], 'quantization': 'fp4'})
        cfg['llm_infer_matrix'].append({'model': 'x/z', 'quantization': 'fp8'})
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'c.yaml'
            path.write_text(yaml.safe_dump(cfg))
            result = subprocess.run([sys.executable, str(ROOT / 'validate_config.py'), '--config', str(path)],
                                    capture_output=True, text=True, check=False)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn('quantization must be fp8', result.stderr)
        self.assertIn('applies only to vLLM', result.stderr)

    def run_combo(self, loaded, expected):
        ticks = itertools.count(step=.001)
        engine = SimpleNamespace(
            generate=lambda prompts, options: [SimpleNamespace(outputs=[SimpleNamespace(token_ids=[1, 2])])],
            llm_engine=SimpleNamespace(model_config=SimpleNamespace(quantization=loaded)))
        sampler = SimpleNamespace(start=lambda: None, stop=lambda **kw: {'energy_j': None})
        with patch.object(vllm_bench, 'LLM', return_value=engine), \
             patch.object(vllm_bench, 'SamplingParams', side_effect=lambda **kw: kw), \
             patch.object(vllm_bench, 'EnergySampler', return_value=sampler), \
             patch.object(vllm_bench, 'detect_gpu_name', return_value='test'), \
             patch.object(vllm_bench.time, 'perf_counter', side_effect=lambda: next(ticks)):
            return vllm_bench.run_combo('m', 'bfloat16', 1, 1, 'p', 3, 3, 2, 0, .01, .8,
                                        expected_quantization=expected)

    def test_loaded_quantization_is_recorded(self):
        self.assertEqual(self.run_combo('fp8', 'fp8')['quantization'], 'fp8')
        self.assertIsNone(self.run_combo(None, None)['quantization'])

    def test_checkpoint_not_loaded_as_fp8_fails(self):
        with self.assertRaisesRegex(ValueError, 'Expected fp8 quantization; vLLM loaded none'):
            self.run_combo(None, 'fp8')


if __name__ == '__main__':
    unittest.main()
