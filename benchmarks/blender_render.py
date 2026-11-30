"""Blender driver and render-only measurement, with no third-party dependencies."""
import hashlib
import json
import math
import os
import re
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time


def settings_hash(settings):
    return hashlib.sha256(json.dumps(settings, sort_keys=True).encode()).hexdigest()


def pci_address(value):
    # Cycles 4.5 CUDA/HIP IDs omit the PCI function suffix.
    buses = re.findall(r'[0-9a-fA-F]{4,8}:[0-9a-fA-F]{2}:[0-9a-fA-F]{2}', value)
    return buses[0].lower().lstrip('0') if len(buses) == 1 else None


def select_devices(devices, backend, mode, requested_pci=None):
    selected = [device for device in devices if device.type == backend]
    if requested_pci is not None:
        available = selected
        selected = []
        requested = requested_pci[:1] if mode == 'single' else requested_pci
        for pci in requested:
            bus = pci_address(pci)
            matches = [device for device in available if bus and pci_address(device.id) == bus]
            if len(matches) != 1 or matches[0] in selected:
                raise ValueError(f'Blender {backend} did not enumerate exactly one device at {pci}')
            selected.append(matches[0])
    elif mode == 'single':
        selected = selected[:1]
    if not selected:
        raise ValueError('No available Blender GPU for backend ' + backend)
    for device in selected:
        if not getattr(device, 'meets_driver_requirement', True):
            raise ValueError(f'Blender {backend} driver requirement not met for {device.name}')
    for device in devices:
        device.use = device in selected
    return selected


def gpu_inventory(backend):
    if backend == 'HIP':
        raw = subprocess.check_output(['rocm-smi', '--showbus', '--json'], text=True, timeout=5)
        return [(card[4:], values['PCI Bus']) for card, values in json.loads(raw).items()
                if card.startswith('card') and card[4:].isdigit()
                and isinstance(values, dict) and isinstance(values.get('PCI Bus'), str)]
    raw = subprocess.check_output(['nvidia-smi', '--query-gpu=index,pci.bus_id',
                                   '--format=csv,noheader,nounits'], text=True, timeout=5)
    return [tuple(item.strip() for item in line.split(','))
            for line in raw.splitlines() if line.count(',') == 1]


def telemetry_devices(selected, inventory):
    """Match Cycles PCI identifiers to telemetry IDs, never device-list order."""
    result = []
    for device in selected:
        bus = pci_address(device.id)
        matches = [identifier for identifier, pci in inventory if bus and pci_address(pci) == bus]
        if len(matches) != 1 or matches[0] in result:
            return None
        result.append(matches[0])
    return result


def energy_sampler(selected, backend, inventory=None):
    if backend not in ('CUDA', 'OPTIX', 'HIP'):
        return None
    try:
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        from energy import EnergySampler
        ids = telemetry_devices(selected, gpu_inventory(backend) if inventory is None else inventory)
        if ids:
            return EnergySampler('amd' if backend == 'HIP' else 'nvidia', physical_device_ids=ids)
    except (ImportError, OSError, ValueError, subprocess.SubprocessError):
        return None


def configure_devices(bpy, backend, mode):
    prefs = bpy.context.preferences.addons['cycles'].preferences
    prefs.compute_device_type = backend
    devices = prefs.get_devices_for_type(backend)
    inventory = requested_pci = None
    if 'BLENDER_PHYSICAL_GPU_IDS' in os.environ:
        inventory = gpu_inventory(backend)
        buses = dict(inventory)
        requested_pci = []
        for index in os.environ['BLENDER_PHYSICAL_GPU_IDS'].split(','):
            bus = buses.get(index, '')
            if not bus or sum(pci_address(pci) == pci_address(bus) for _, pci in inventory) != 1:
                raise ValueError(f'Cannot resolve PCI address for physical GPU {index}')
            requested_pci.append(bus)
    return select_devices(devices, backend, mode, requested_pci), inventory


def check_cycles():
    import bpy
    backend = os.environ['BLENDER_GPU_BACKEND']
    selected, _ = configure_devices(bpy, backend, 'all')
    if '--require-rtx' in sys.argv and any('RTX' not in d.name.upper().split() for d in selected):
        raise ValueError('Automatic OptiX requires RTX cards for every selected GPU')
    print(f'Blender {bpy.app.version_string} found {len(selected)} qualified {backend} GPU(s)')


def env_number(name, cast=float, default=None, environ=None):
    env = os.environ if environ is None else environ
    raw = env.get(name, '')
    if raw in ('', None):
        return default
    value = cast(raw)
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError(f'{name} must be finite')
    return value


def apply_render_overrides(scene, environ=None):
    """Optional heavier render settings used by power-limit sweeps."""
    percentage = env_number('BLENDER_RESOLUTION_PERCENTAGE', int, environ=environ)
    samples = env_number('BLENDER_SAMPLES', int, environ=environ)
    if percentage is not None:
        if not 1 <= percentage <= 400:
            raise ValueError('BLENDER_RESOLUTION_PERCENTAGE must be between 1 and 400')
        scene.render.resolution_percentage = percentage
    if samples is not None:
        if samples <= 0:
            raise ValueError('BLENDER_SAMPLES must be positive')
        scene.cycles.samples = samples


def render_in_blender():
    entered = time.monotonic()
    import bpy
    output = Path(os.environ['BLENDER_TIMING_OUTPUT'])
    try:
        backend = os.environ.get('BLENDER_GPU_BACKEND', 'CUDA')
        selected, inventory = configure_devices(bpy, backend, os.environ['BLENDER_BENCH_MODE'])
        scene = bpy.context.scene
        scene.render.engine = 'CYCLES'
        scene.cycles.device = 'GPU'
        scene.frame_set(int(os.environ.get('FRAME', '1')))
        apply_render_overrides(scene)
        warmup_renders = env_number('BLENDER_WARMUP_RENDERS', int, 0)
        min_render_s = env_number('BLENDER_MIN_RENDER_S', float, 0.0)
        start_at = env_number('BLENDER_START_AT', float)
        settings = dict(engine=scene.render.engine, samples=scene.cycles.samples,
                        width=scene.render.resolution_x, height=scene.render.resolution_y,
                        resolution_percentage=scene.render.resolution_percentage,
                        denoising=scene.cycles.use_denoising,
                        denoiser=getattr(scene.cycles, 'denoiser', None),
                        use_adaptive_sampling=scene.cycles.use_adaptive_sampling,
                        adaptive_threshold=scene.cycles.adaptive_threshold,
                        adaptive_min_samples=scene.cycles.adaptive_min_samples,
                        seed=scene.cycles.seed, frame=scene.frame_current,
                        max_bounces=scene.cycles.max_bounces,
                        use_persistent_data=scene.render.use_persistent_data)
        # Warm-up renders absorb BVH build and kernel load so sustained timing
        # reflects steady-state rendering, not scene preparation.
        warmup_times = []
        for _ in range(warmup_renders):
            warm_start = time.perf_counter()
            if 'FINISHED' not in bpy.ops.render.render(write_still=False):
                raise ValueError('Blender warm-up render did not finish successfully')
            warmup_times.append(time.perf_counter() - warm_start)
        late_start_s = 0.0
        if start_at is not None:
            # Concurrent per-GPU renders begin together on the shared monotonic clock.
            late_start_s = max(0.0, time.monotonic() - start_at)
            time.sleep(max(0.0, start_at - time.monotonic()))
        sampler = energy_sampler(selected, backend, inventory)
        if sampler:
            sampler.start()
        start = time.perf_counter()
        render_times = []
        try:
            while True:
                frame_start = time.perf_counter()
                result = bpy.ops.render.render(write_still=False)
                if 'FINISHED' not in result:
                    raise ValueError('Blender render did not finish successfully')
                render_times.append(time.perf_counter() - frame_start)
                if time.perf_counter() - start >= min_render_s:
                    break
        finally:
            ended = time.perf_counter()
            energy = sampler.stop(start, ended) if sampler else {
                'energy_j': None, 'power_sampler_available': False,
                'energy_unavailable_reason': 'Blender device IDs lack verified telemetry mapping'}
        elapsed = ended - start
        if not render_times or not math.isfinite(elapsed) or elapsed <= 0:
            raise ValueError('Blender render did not finish successfully')
        per_frame = sum(render_times) / len(render_times)
        # time_s stays per frame, as in single-render runs, so reports compare like with like.
        sustained = dict(frames_rendered=len(render_times), frames_per_min=len(render_times) / elapsed * 60,
                         measured_window_s=elapsed,
                         min_render_s=min_render_s or None, warmup_renders=warmup_renders,
                         warmup_render_s=sum(warmup_times) / len(warmup_times) if warmup_times else None,
                         late_start_s=late_start_s if start_at is not None else None)
        row = dict(status='ok', **settings, render_settings_sha256=settings_hash(settings),
                   blender_version=bpy.app.version_string, num_gpus=len(selected), gpu_count=len(selected),
                   gpu_backend='amd' if backend == 'HIP' else 'nvidia',
                   device_ids=[d.id for d in selected], device_names=[d.name for d in selected],
                   render_time_s=per_frame, time_s=per_frame,
                   startup_load_time_s=entered-float(os.environ['BLENDER_PROCESS_START']),
                   timing_method='blender_render_operator_v1' if not (min_render_s or warmup_renders)
                   else 'blender_render_operator_sustained_v2',
                   **sustained, **energy)
    except Exception as exc:
        row = dict(status='failed', error=str(exc))
    output.write_text(json.dumps(row, allow_nan=False))


def run_renderer(command, env):
    """Preserve Blender output and catch render errors that leave exit code zero."""
    error = None
    with subprocess.Popen(command, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                          text=True, errors='replace') as process:
        for line in process.stdout:
            print(line, end='', flush=True)
            match = re.search(r'\|\s*ERROR\b\s*(.*)', line)
            if match and error is None:
                error = match.group(1).strip() or 'Blender logged an error'
        return process.wait(), error


def run_scene(binary, scene, mode, env):
    row = dict(suite='blender', scene=scene.name, mode=mode,
               backend=env.get('BLENDER_GPU_BACKEND', 'CUDA'),
               repeat_index=int(env.get('REPEAT_INDEX', '1')),
               repeat_count=int(env.get('REPEAT_COUNT', '1')),
               benchmark_profile=env.get('BENCHMARK_PROFILE', 'general'))
    if not scene.is_file():
        return dict(row, status='failed', error='missing scene')
    with scene.open('rb') as source:
        digest = hashlib.sha256()
        for block in iter(lambda: source.read(1024 * 1024), b''):
            digest.update(block)
    row['scene_sha256'] = digest.hexdigest()
    with tempfile.TemporaryDirectory(prefix='blender-timing-') as temporary:
        output = Path(temporary) / 'timing.json'
        process_env = dict(env, BLENDER_TIMING_OUTPUT=str(output), BLENDER_BENCH_MODE=mode,
                           BLENDER_PROCESS_START=str(time.monotonic()))
        start = float(process_env['BLENDER_PROCESS_START'])
        try:
            returncode, render_error = run_renderer(
                [binary, '-b', str(scene), '--python', str(Path(__file__).resolve()),
                 '--', '--inside-blender'], process_env)
            row.update(end_to_end_time_s=time.monotonic()-start, rc=returncode)
            if render_error:
                raise ValueError(render_error)
            if returncode:
                raise ValueError('Blender process failed with exit code ' + str(returncode))
            measurement = json.loads(output.read_text())
            if measurement.get('status') != 'ok':
                raise ValueError(measurement.get('error', 'Blender render failed'))
            elapsed = measurement.get('render_time_s')
            if not isinstance(elapsed, (int, float)) or not math.isfinite(elapsed) or elapsed <= 0:
                raise ValueError('Missing or invalid render-only timing')
            if measurement.get('num_gpus', 0) < 1:
                raise ValueError('No GPU rendered the scene')
            row.update(measurement)
        except (OSError, ValueError) as exc:
            row.update(status='failed', error=str(exc))
    return row


def combine_per_gpu(measurements):
    """Merge concurrent one-GPU renders into a single host-level row."""
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from energy import aggregate_energy
    ok = [m for m in measurements if m.get('status') == 'ok']
    if len(ok) != len(measurements) or not ok:
        errors = [f"gpu{m.get('physical_gpu', '?')}: {m.get('error', 'failed')}"
                  for m in measurements if m.get('status') != 'ok']
        return dict(status='failed', error=' | '.join(errors) or 'no GPU rendered the scene')
    first = ok[0]
    keys = ('engine', 'samples', 'width', 'height', 'resolution_percentage', 'denoising', 'denoiser',
            'use_adaptive_sampling', 'adaptive_threshold', 'adaptive_min_samples', 'seed', 'frame',
            'max_bounces', 'use_persistent_data', 'render_settings_sha256', 'blender_version',
            'gpu_backend', 'timing_method', 'min_render_s', 'warmup_renders')
    if len({m.get('render_settings_sha256') for m in ok}) != 1:
        return dict(status='failed', error='Per-GPU renders used different render settings')
    row = {key: first.get(key) for key in keys}
    frames = sum(m['frames_rendered'] for m in ok)
    row.update(status='ok', num_gpus=len(ok), gpu_count=len(ok),
               device_ids=[d for m in ok for d in m.get('device_ids', [])],
               device_names=[d for m in ok for d in m.get('device_names', [])],
               frames_rendered=frames,
               frames_per_min=sum(m['frames_per_min'] for m in ok),
               render_time_s=sum(m['render_time_s'] * m['frames_rendered'] for m in ok) / frames,
               time_s=sum(m['render_time_s'] * m['frames_rendered'] for m in ok) / frames,
               measured_window_s=max(m.get('measured_window_s') or 0 for m in ok),
               startup_load_time_s=max(m.get('startup_load_time_s') or 0 for m in ok),
               late_start_s=max(m.get('late_start_s') or 0 for m in ok))
    row.update(aggregate_energy(ok))
    return row


def run_scene_per_gpu(binary, scene, env):
    """One independent Blender per GPU, all starting on a shared clock."""
    import threading
    gpus = [g for g in env.get('BLENDER_PHYSICAL_GPU_IDS', '').split(',') if g]
    row = dict(suite='blender', scene=scene.name, mode='per_gpu',
               backend=env.get('BLENDER_GPU_BACKEND', 'CUDA'),
               repeat_index=int(env.get('REPEAT_INDEX', '1')),
               repeat_count=int(env.get('REPEAT_COUNT', '1')),
               benchmark_profile=env.get('BENCHMARK_PROFILE', 'general'))
    if not gpus:
        return dict(row, status='failed', error='per_gpu mode requires BLENDER_PHYSICAL_GPU_IDS')
    if not scene.is_file():
        return dict(row, status='failed', error='missing scene')
    with scene.open('rb') as source:
        digest = hashlib.sha256()
        for block in iter(lambda: source.read(1024 * 1024), b''):
            digest.update(block)
    row['scene_sha256'] = digest.hexdigest()
    delay = env_number('BLENDER_SYNC_DELAY_S', float, 90.0, env)
    start_at = time.monotonic() + delay
    measurements = [None] * len(gpus)
    with tempfile.TemporaryDirectory(prefix='blender-timing-') as temporary:
        def worker(index, gpu):
            output = Path(temporary) / f'timing_{index}.json'
            process_env = dict(env, BLENDER_TIMING_OUTPUT=str(output), BLENDER_BENCH_MODE='single',
                               BLENDER_PHYSICAL_GPU_IDS=gpu, BLENDER_START_AT=repr(start_at),
                               BLENDER_PROCESS_START=str(time.monotonic()))
            try:
                returncode, render_error = run_renderer(
                    [binary, '-b', str(scene), '--python', str(Path(__file__).resolve()),
                     '--', '--inside-blender'], process_env)
                if render_error:
                    raise ValueError(render_error)
                if returncode:
                    raise ValueError('Blender process failed with exit code ' + str(returncode))
                result = json.loads(output.read_text())
            except (OSError, ValueError) as exc:
                result = dict(status='failed', error=str(exc))
            result['physical_gpu'] = gpu
            measurements[index] = result
        started = time.monotonic()
        threads = [threading.Thread(target=worker, args=(i, g)) for i, g in enumerate(gpus)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        row['end_to_end_time_s'] = time.monotonic() - started
    row.update(combine_per_gpu(measurements))
    return row


def blender_modes(env):
    if env.get('BENCHMARK_PROFILE') == 'single_gpu_baseline':
        return ['single']
    raw = env.get('BLENDER_MODES')
    modes = json.loads(raw) if raw else ['single', 'all']
    if not isinstance(modes, list) or not modes or any(m not in ('single', 'all', 'per_gpu') for m in modes):
        raise ValueError('BLENDER_MODES must be a JSON list of single, all, per_gpu')
    return modes


def main():
    env = dict(os.environ)
    if env.get('BLENDER_ENABLED', '1') != '1':
        return
    scenes_dir = Path(env.get('SCENES_DIR', 'assets/blender'))
    results_dir = Path(env.get('RESULTS_DIR', str(scenes_dir / 'results')))
    results = Path(env.get('RESULTS_JSON', str(results_dir / 'bench_results_cuda.json')))
    metrics = Path(env.get('METRICS_JSONL', str(results_dir / 'metrics.jsonl')))
    scenes = json.loads(env.get('BLENDER_SCENES_JSON', env.get('SCENES_JSON', '[]')))
    if scenes is not None and (not isinstance(scenes, list) or any(not isinstance(s, str) for s in scenes)):
        raise ValueError('Blender scenes must be a JSON list of paths')
    scenes = scenes or ['BMW27.blend', 'classroom.blend']
    binary = env.get('BLENDER_BIN') or shutil.which('blender') or 'blender'
    modes = blender_modes(env)
    rows = []
    for name in scenes:
        scene = Path(name)
        if not scene.is_file():
            scene = scenes_dir / name
        if not scene.is_file() and scenes_dir.is_dir():
            matches = sorted(scenes_dir.glob('*/' + Path(name).name))
            if matches:
                scene = matches[0]
        for mode in modes:
            if mode == 'per_gpu':
                rows.append(run_scene_per_gpu(binary, scene, env))
            else:
                rows.append(run_scene(binary, scene, mode, env))
    results.parent.mkdir(parents=True, exist_ok=True)
    metrics.parent.mkdir(parents=True, exist_ok=True)
    results.write_text(json.dumps(rows, indent=2, allow_nan=False) + '\n')
    with metrics.open('a') as sink:
        for row in rows:
            sink.write(json.dumps(row, allow_nan=False) + '\n')
    return 1 if any(row['status'] == 'failed' for row in rows) else 0


if __name__ == '__main__':
    if '--check-cycles' in sys.argv:
        check_cycles()
    elif '--inside-blender' in sys.argv:
        render_in_blender()
    else:
        raise SystemExit(main())
