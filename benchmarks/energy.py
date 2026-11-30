"""Board energy from timestamped samples; unavailable telemetry stays missing."""
import ctypes
import json
import math
import os
from pathlib import Path
import re
import subprocess
import threading
import time

METHOD = 'board_power_trapezoid_v1'
DEFAULT_INTERVAL_S = 0.25
# NVML clock-event (throttle) reason bits.
REASON_SW_POWER_CAP = 0x4
REASON_HW_SLOWDOWN = 0x8
REASON_SW_THERMAL = 0x20
REASON_HW_THERMAL = 0x40
REASON_HW_POWER_BRAKE = 0x80
# A workload is reported power-bound when the driver held clocks at the power
# cap for most of the window and the board drew close to the enforced limit.
POWER_BOUND_CAP_FRACTION = 0.5
POWER_BOUND_UTILIZATION = 0.9
# Replicated workers share a start barrier but finish their last iteration at
# slightly different times; per-GPU energy stays valid within this skew.
MAX_WORKER_WINDOW_SKEW = 0.10
NVIDIA_SMI_FIELDS = 'power.draw,clocks.sm,temperature.gpu,clocks_throttle_reasons.active,enforced.power.limit'


def default_interval(environ=None):
    env = os.environ if environ is None else environ
    try:
        value = float(env.get('BENCHMARK_POWER_INTERVAL_S', DEFAULT_INTERVAL_S))
    except (TypeError, ValueError):
        return DEFAULT_INTERVAL_S
    return value if math.isfinite(value) and value > 0 else DEFAULT_INTERVAL_S


def _finite(value):
    try:
        value = float(value)
    except (TypeError, ValueError):
        return None
    return value if math.isfinite(value) else None


def parse_nvidia_smi_rows(raw):
    """Parse power-only or full telemetry rows from nvidia-smi."""
    powers, telemetry = [], []
    for line in raw.splitlines():
        if not line.strip():
            continue
        fields = [field.strip() for field in line.split(',')]
        power = _finite(fields[0])
        if power is None or power < 0:
            return None, None
        powers.append(power)
        if len(fields) >= 5:
            try:
                reasons = int(fields[3], 16) if fields[3].lower().startswith('0x') else int(fields[3])
            except ValueError:
                reasons = None
            telemetry.append(dict(sm_clock_mhz=_finite(fields[1]), temp_c=_finite(fields[2]),
                                  reasons=reasons, limit_w=_finite(fields[4])))
    return powers, telemetry or None


def summarize_telemetry(samples, started, ended, mean_power_w):
    """Reduce per-sample, per-GPU telemetry inside the measured window."""
    window = [gpus for t, gpus in samples if gpus and started is not None and ended is not None
              and started <= t <= ended]
    result = dict(power_limit_w=None, power_limit_per_gpu_w=None, power_cap_utilization=None,
                  sm_clock_mhz_mean=None, gpu_temp_c_max=None, sw_power_cap_fraction=None,
                  thermal_throttle_fraction=None, hw_slowdown_fraction=None, power_bound=None,
                  telemetry_sample_count=len(window))
    if not window:
        return result
    limits = [[g.get('limit_w') for g in gpus] for gpus in window]
    last = next((row for row in reversed(limits) if row and all(v is not None for v in row)), None)
    if last:
        result['power_limit_per_gpu_w'] = last
        result['power_limit_w'] = sum(last)
    clocks = [g['sm_clock_mhz'] for gpus in window for g in gpus if g.get('sm_clock_mhz') is not None]
    temps = [g['temp_c'] for gpus in window for g in gpus if g.get('temp_c') is not None]
    reasons = [g['reasons'] for gpus in window for g in gpus if g.get('reasons') is not None]
    if clocks:
        result['sm_clock_mhz_mean'] = sum(clocks) / len(clocks)
    if temps:
        result['gpu_temp_c_max'] = max(temps)
    if reasons:
        frac = lambda mask: sum(bool(r & mask) for r in reasons) / len(reasons)
        result['sw_power_cap_fraction'] = frac(REASON_SW_POWER_CAP | REASON_HW_POWER_BRAKE)
        result['thermal_throttle_fraction'] = frac(REASON_SW_THERMAL | REASON_HW_THERMAL)
        result['hw_slowdown_fraction'] = frac(REASON_HW_SLOWDOWN)
    if result['power_limit_w'] and mean_power_w is not None:
        result['power_cap_utilization'] = mean_power_w / result['power_limit_w']
    result['power_bound'] = classify_power_bound(result['sw_power_cap_fraction'],
                                                 result['power_cap_utilization'])
    return result


def classify_power_bound(cap_fraction, utilization):
    if cap_fraction is None or utilization is None:
        return None
    return cap_fraction >= POWER_BOUND_CAP_FRACTION and utilization >= POWER_BOUND_UTILIZATION


def physical_devices(backend, indices, environ=None):
    env = os.environ if environ is None else environ
    key = 'HIP_VISIBLE_DEVICES' if backend == 'amd' else 'CUDA_VISIBLE_DEVICES'
    raw = env.get(key, env.get('CUDA_VISIBLE_DEVICES') if backend == 'amd' else None)
    visible = raw.split(',') if raw is not None else None
    return [visible[i].strip() if visible is not None else str(i) for i in indices]


def hip_pci_devices(indices):
    """Resolve logical ordinals using the HIP library already used by the workload.

    Loading a different system HIP runtime could apply a different visibility/order
    policy. If no unique loaded runtime can be identified, telemetry stays missing.
    """
    try:
        paths = {line.split()[-1] for line in Path('/proc/self/maps').read_text().splitlines()
                 if '/libamdhip64.so' in line and line.split()[-1].startswith('/')}
        if len(paths) != 1:
            return None
        runtime = ctypes.CDLL(paths.pop())
        query = runtime.hipDeviceGetPCIBusId
        query.argtypes = [ctypes.c_char_p, ctypes.c_int, ctypes.c_int]
        query.restype = ctypes.c_int
        buses = []
        for index in indices:
            bus = ctypes.create_string_buffer(32)
            if query(bus, len(bus), index) != 0:
                return None
            buses.append(bus.value.decode('ascii').lower())
        return buses
    except (OSError, AttributeError, ValueError, UnicodeError):
        return None


def match_rocm_devices(buses, payload):
    if not buses or not isinstance(payload, dict):
        return None
    devices = []
    for bus in buses:
        matches = [name[4:] for name, card in payload.items()
                   if re.fullmatch(r'card[0-9]+', name) and isinstance(card, dict)
                   and str(card.get('PCI Bus', '')).strip().lower() == bus.lower()]
        if len(matches) != 1:
            return None
        devices.append(matches[0])
    return devices if len(set(devices)) == len(devices) else None


def parse_rocm_power(payload, device_ids):
    if not isinstance(payload, dict):
        return None
    fields = ('Current Socket Graphics Package Power (W)', 'Average Graphics Package Power (W)',
              'Current Graphics Package Power (W)')
    values = []
    for device in device_ids:
        card = payload.get('card' + str(device), {})
        if not isinstance(card, dict):
            return None
        value = next((card[name] for name in fields if name in card), None)
        try:
            value = float(str(value).split()[0])
        except (TypeError, ValueError, IndexError):
            return None
        if not math.isfinite(value) or value < 0:
            return None
        values.append(value)
    return sum(values) if values else None


def integrate_samples(samples, started, ended, max_gap):
    if (not all(math.isfinite(value) for value in (started, ended, max_gap))
            or max_gap <= 0 or ended <= started or len(samples) < 2
            or any(not math.isfinite(t) for t, _ in samples)
            or any(b[0] <= a[0] for a, b in zip(samples, samples[1:]))):
        return None, 0.0
    energy = covered = 0.0
    for (left, a), (right, b) in zip(samples, samples[1:]):
        lo, hi = max(left, started), min(right, ended)
        if hi <= lo:
            continue
        if right <= left or right-left > max_gap or any(v is None or not math.isfinite(v) or v < 0 for v in (a, b)):
            continue
        start_w = a + (b-a)*(lo-left)/(right-left)
        end_w = a + (b-a)*(hi-left)/(right-left)
        energy += (start_w+end_w)*0.5*(hi-lo)
        covered += hi-lo
    coverage = min(1.0, covered/(ended-started))
    return (energy if coverage >= 1-1e-9 else None), coverage


class EnergySampler:
    def __init__(self, backend, device_indices=None, interval_s=None, *, physical_device_ids=None):
        if interval_s is None:
            interval_s = default_interval()
        if interval_s <= 0:
            raise ValueError('Power interval must be positive')
        self.backend, self.interval = backend, interval_s
        self.device_indices = device_indices if device_indices is not None else [0]
        self.device_ids = (list(map(str, physical_device_ids)) if physical_device_ids is not None
                           else [] if backend == 'amd' else physical_devices(backend, self.device_indices))
        self.mapping_verified = backend != 'amd' or physical_device_ids is not None
        self.unavailable_reason = None
        self.samples = []
        self.telemetry = []
        self._last_telemetry = None
        self._stop = threading.Event()
        self._thread = None
        self._nvml = None
        self._handles = []
        self.result = None

    def _read(self):
        try:
            if self.backend == 'amd':
                if not self.mapping_verified:
                    return None
                raw = subprocess.check_output(['rocm-smi', '--showpower', '--json'], text=True,
                                              stderr=subprocess.DEVNULL, timeout=2)
                return parse_rocm_power(json.loads(raw), self.device_ids)
            if self._nvml is not None and len(self._handles) == len(self.device_ids):
                self._last_telemetry = [self._nvml_telemetry(h) for h in self._handles]
                return sum(self._nvml.nvmlDeviceGetPowerUsage(h)/1000 for h in self._handles)
            if self.backend == 'nvidia':
                raw = subprocess.check_output(['nvidia-smi', '--query-gpu=' + NVIDIA_SMI_FIELDS,
                    '--format=csv,noheader,nounits', '--id=' + ','.join(self.device_ids)],
                    text=True, stderr=subprocess.DEVNULL, timeout=2)
                values, telemetry = parse_nvidia_smi_rows(raw)
                if values is not None and len(values) == len(self.device_ids):
                    self._last_telemetry = telemetry
                    return sum(values)
        except Exception:
            pass
        return None

    def _nvml_telemetry(self, handle):
        nvml = self._nvml
        def query(*names_and_args):
            for name, args in names_and_args:
                function = getattr(nvml, name, None)
                if function is None:
                    continue
                try:
                    return function(handle, *args)
                except Exception:
                    continue
            return None
        clock = query(('nvmlDeviceGetClockInfo', (getattr(nvml, 'NVML_CLOCK_SM', 1),)))
        temp = query(('nvmlDeviceGetTemperature', (getattr(nvml, 'NVML_TEMPERATURE_GPU', 0),)))
        reasons = query(('nvmlDeviceGetCurrentClocksEventReasons', ()),
                        ('nvmlDeviceGetCurrentClocksThrottleReasons', ()))
        limit = query(('nvmlDeviceGetEnforcedPowerLimit', ()))
        return dict(sm_clock_mhz=_finite(clock), temp_c=_finite(temp),
                    reasons=int(reasons) if reasons is not None else None,
                    limit_w=_finite(limit) / 1000 if _finite(limit) is not None else None)

    def _sample(self):
        self._last_telemetry = None
        value = self._read()
        now = time.perf_counter()
        self.samples.append((now, value))
        if self._last_telemetry:
            self.telemetry.append((now, self._last_telemetry))

    def _loop(self):
        while not self._stop.wait(self.interval):
            self._sample()

    def start(self):
        if hasattr(self, 'started'):
            raise RuntimeError('EnergySampler is single-use')
        if self.backend == 'amd' and not self.mapping_verified:
            try:
                buses = hip_pci_devices(self.device_indices)
                raw = subprocess.check_output(['rocm-smi', '--showbus', '--json'], text=True,
                                              stderr=subprocess.DEVNULL, timeout=2) if buses else '{}'
                devices = match_rocm_devices(buses, json.loads(raw))
                self.mapping_verified = devices is not None
                self.device_ids = devices or []
            except (OSError, ValueError, subprocess.SubprocessError):
                self.mapping_verified = False
                self.device_ids = []
            if not self.mapping_verified:
                self.unavailable_reason = 'unverified_hip_to_smi_pci_mapping'
        if self.backend == 'nvidia':
            try:
                import pynvml
                pynvml.nvmlInit()
                self._nvml = pynvml
                self._handles = [pynvml.nvmlDeviceGetHandleByIndex(int(d)) if d.isdigit()
                                 else pynvml.nvmlDeviceGetHandleByUUID(d.encode()) for d in self.device_ids]
            except Exception:
                self._handles = []
        self._sample()
        self.started = self.samples[-1][0]
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()
        return self.started

    def stop(self, started_s=None, ended_s=None):
        if self.result is not None:
            return self.result
        ended = time.perf_counter() if ended_s is None else ended_s
        started = self.started if started_s is None else started_s
        self._stop.set()
        if self._thread is not None:
            self._thread.join()
        self._sample()
        energy, coverage = integrate_samples(self.samples, started, ended, self.interval*3)
        in_window = sum(started <= t <= ended and watts is not None
                        and math.isfinite(watts) and watts >= 0 for t, watts in self.samples)
        if in_window < 3:
            energy = None
            self.unavailable_reason = self.unavailable_reason or 'insufficient_in_window_samples'
        elif energy is None:
            self.unavailable_reason = self.unavailable_reason or 'incomplete_power_coverage'
        if self._nvml is not None:
            try:
                self._nvml.nvmlShutdown()
            except Exception:
                pass
        self.result = dict(energy_j=energy, mean_power_w=energy/(ended-started) if energy is not None else None,
                           power_sampler_available=energy is not None, energy_method=METHOD,
                           power_sample_count=len(self.samples), power_coverage=coverage,
                           power_device_ids=self.device_ids, power_interval_s=self.interval,
                           power_unavailable_reason=self.unavailable_reason,
                           power_started_s=started, power_ended_s=ended)
        self.result['power_source'] = ('rocm-smi' if self.backend == 'amd' else
                                       'nvml' if self._handles else 'nvidia-smi')
        self.result.update(summarize_telemetry(self.telemetry, started, ended,
                                               self.result['mean_power_w']))
        return self.result

    def __enter__(self):
        self.start()
        return self

    def __exit__(self, *args):
        self.stop()


TELEMETRY_KEYS = ('power_limit_w', 'power_limit_per_gpu_w', 'power_cap_utilization', 'sm_clock_mhz_mean',
                  'gpu_temp_c_max', 'sw_power_cap_fraction', 'thermal_throttle_fraction',
                  'hw_slowdown_fraction', 'power_bound', 'telemetry_sample_count')


def _weighted(rows, key, weights):
    pairs = [(r.get(key), w) for r, w in zip(rows, weights) if r.get(key) is not None]
    total = sum(w for _, w in pairs)
    return sum(v * w for v, w in pairs) / total if pairs and total > 0 else None


def aggregate_telemetry(rows, mean_power_w):
    result = {key: None for key in TELEMETRY_KEYS}
    if not rows or any(r.get('power_limit_per_gpu_w') is None for r in rows):
        return result
    weights = [len(r['power_limit_per_gpu_w']) for r in rows]
    limits = [v for r in rows for v in r['power_limit_per_gpu_w']]
    result['power_limit_per_gpu_w'] = limits
    result['power_limit_w'] = sum(limits)
    result['power_cap_utilization'] = mean_power_w / result['power_limit_w'] if mean_power_w is not None and result['power_limit_w'] else None
    for key in ('sm_clock_mhz_mean', 'sw_power_cap_fraction', 'thermal_throttle_fraction', 'hw_slowdown_fraction'):
        result[key] = _weighted(rows, key, weights)
    temps = [r['gpu_temp_c_max'] for r in rows if r.get('gpu_temp_c_max') is not None]
    result['gpu_temp_c_max'] = max(temps) if temps else None
    result['telemetry_sample_count'] = sum(r.get('telemetry_sample_count') or 0 for r in rows)
    result['power_bound'] = classify_power_bound(result['sw_power_cap_fraction'], result['power_cap_utilization'])
    return result


def aggregate_energy(rows):
    """Combine per-GPU worker energy measured over each worker's own window.

    Replicated workers start on a shared barrier but finish their final
    iteration at slightly different times. Each worker's energy covers exactly
    the work it reports, so totals and work-per-joule stay exact; mean power is
    the sum of per-worker average power. Windows that are not substantially the
    same interval are rejected.
    """
    result = dict(energy_j=None, mean_power_w=None, power_sampler_available=False, energy_method=METHOD)
    result.update({key: None for key in TELEMETRY_KEYS})
    if not rows or any(not r.get('power_sampler_available') or r.get('energy_method') != METHOD or r.get('energy_j') is None or not math.isfinite(r['energy_j']) or r['energy_j'] < 0 for r in rows):
        return result
    ids = [d for row in rows for d in row.get('power_device_ids', [])]
    starts = [r.get('power_started_s') for r in rows]
    ends = [r.get('power_ended_s') for r in rows]
    if not ids or len(set(ids)) != len(ids) or None in starts or None in ends:
        return result
    durations = [end - start for start, end in zip(starts, ends)]
    if min(durations) <= 0:
        return result
    skew = max(max(starts) - min(starts), max(ends) - min(ends))
    if skew > max(0.001, MAX_WORKER_WINDOW_SKEW * min(durations)):
        return result
    energy = sum(r['energy_j'] for r in rows)
    mean_power = sum(r['energy_j'] / d for r, d in zip(rows, durations))
    result.update(energy_j=energy, mean_power_w=mean_power, power_sampler_available=True,
                  power_device_ids=ids, power_started_s=min(starts), power_ended_s=max(ends),
                  power_window_skew_s=skew,
                  power_sample_count=sum(r.get('power_sample_count', 0) for r in rows), power_coverage=1.0)
    result.update(aggregate_telemetry(rows, mean_power))
    return result
