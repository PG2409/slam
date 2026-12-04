"""Optional, low-rate advisory bridge from processed SLAM results to baseairouting/jev."""
import json
import re
import subprocess
from pathlib import Path

from utils.mental_model import update as update_mental_model


SLAM_ROOT = Path(__file__).resolve().parents[1]
ROUTE_ROOT = SLAM_ROOT.parent / 'baseairouting'


def _evidence(output):
    output = Path(output)
    summary_path = output / 'summary.json'
    if not summary_path.is_file():
        raise FileNotFoundError(f'No processed SLAM summary at {summary_path}')
    summary = json.loads(summary_path.read_text(encoding='utf-8'))
    rows_path = output / 'trajectory.jsonl'
    rows = [json.loads(line) for line in rows_path.read_text(encoding='utf-8').splitlines() if line.strip()]
    if not rows:
        raise ValueError('SLAM result has no trajectory states')

    sigma = [max(map(float, row.get('position_sigma_m', [])))
             for row in rows if row.get('position_sigma_m')]
    tracking = {}
    sensor_status = {}
    nis = []
    feature_counts = []
    for row in rows:
        mode = row.get('tracking', 'UNKNOWN')
        tracking[mode] = tracking.get(mode, 0) + 1
        for sensor, status in row.get('sensors', {}).items():
            counts = sensor_status.setdefault(sensor, {})
            counts[status] = counts.get(status, 0) + 1
        update = row.get('last_update') or {}
        if update.get('accepted') is True and isinstance(update.get('nis'), (int, float)):
            nis.append(float(update['nis']))
        if isinstance(row.get('tracked_features'), int):
            feature_counts.append(row['tracked_features'])
    diagnostics_path = output / 'diagnostics.json'
    diagnostics = json.loads(diagnostics_path.read_text(encoding='utf-8')) if diagnostics_path.is_file() else []
    relocalizations = sum(d.get('kind') == 'relocalized_fixed_anchor' for d in diagnostics)
    detections_path = output / 'detections.json'
    detections = json.loads(detections_path.read_text(encoding='utf-8')) if detections_path.is_file() else []
    durations = [float(row['timestamp_s']) for row in rows if isinstance(row.get('timestamp_s'), (int, float))]
    evaluation_path = output / 'evaluation.json'
    evaluation = json.loads(evaluation_path.read_text(encoding='utf-8')) if evaluation_path.is_file() else None
    return {
        'dataset_folder': output.parent.name,
        'processed_folder': output.name,
        'frames': summary.get('frames'),
        'state_samples': summary.get('state_samples'),
        'calibration_verified': summary.get('calibration_verified'),
        'marker_count': summary.get('marker_count'),
        'measurement_counts': summary.get('counts'),
        'tracking_counts': tracking,
        'sensor_status_counts': sensor_status,
        'max_axis_position_sigma_m': max(sigma) if sigma else None,
        'median_max_axis_position_sigma_m': sorted(sigma)[len(sigma) // 2] if sigma else None,
        'accepted_marker_detections': sum(d.get('accepted') is True for d in detections),
        'rejected_marker_detections': sum(d.get('accepted') is False for d in detections),
        'accepted_innovation_nis_count': len(nis),
        'maximum_accepted_innovation_nis': max(nis) if nis else None,
        'median_tracked_features_per_frame': sorted(feature_counts)[len(feature_counts) // 2] if feature_counts else None,
        'relocalizations': relocalizations,
        'trajectory_duration_s': max(durations) - min(durations) if durations else None,
        'runtime_s': summary.get('runtime_s'),
        'independent_evaluation': evaluation,
    }


def _audit_answer(text, evidence):
    """Flag detectable unsupported claims; a clean result is not proof of truth."""
    evidence_json = json.dumps(evidence, sort_keys=True)
    normalized_text = re.sub(r'(?m)^\s*\d+[.)]\s*', '', text)
    supported_numbers = set(re.findall(r'(?<![A-Za-z])\d+(?:\.\d+)?', evidence_json))
    answer_numbers = set(re.findall(r'(?<![A-Za-z])\d+(?:\.\d+)?', normalized_text))
    warnings = []
    invented_numbers = sorted(answer_numbers - supported_numbers)
    if invented_numbers:
        warnings.append({'kind': 'numeric_value_not_in_evidence', 'values': invented_numbers})
    if 'depth' in text.lower() and 'depth' not in evidence_json.lower():
        warnings.append({'kind': 'unsupported_topic', 'topic': 'depth'})
    known_keys = set()
    key_values = {}
    def collect_keys(value):
        if isinstance(value, dict):
            for key, child in value.items():
                known_keys.add(key)
                key_values.setdefault(key, []).append(child)
                collect_keys(child)
        elif isinstance(value, list):
            for child in value:
                collect_keys(child)
    collect_keys(evidence)
    named_fields = set(re.findall(r'`([A-Za-z][A-Za-z0-9_]*)`', text))
    named_fields.update(re.findall(r'(?m)^\s*[*-]\s*([A-Za-z][A-Za-z0-9_]*)\s*:', text))
    unsupported_fields = sorted(named_fields - known_keys)
    if unsupported_fields:
        warnings.append({'kind': 'field_not_in_evidence', 'fields': unsupported_fields})
    section = ''
    fields_reported_unknown = []
    for line in text.splitlines():
        heading = re.search(r'\*\*([^*]+)\*\*', line)
        if heading:
            section = heading.group(1).strip().lower()
        if section.startswith('unknown'):
            field = re.search(r'[*-]\s*`?([A-Za-z][A-Za-z0-9_]*)`?\s*:', line)
            if field:
                name = field.group(1)
                if any(value is not None for value in key_values.get(name, [])):
                    fields_reported_unknown.append(name)
    if fields_reported_unknown:
        warnings.append({'kind': 'known_field_reported_as_unknown', 'fields': sorted(set(fields_reported_unknown))})
    if evidence.get('calibration_verified') is True and re.search(
        r'calibration[^.\n]{0,50}(not measured|unverified|not verified)', text.lower()
    ):
        warnings.append({'kind': 'contradicts_calibration_flag'})
    return {
        'status': 'no_detectable_flags' if not warnings else 'flags_found',
        'warnings': warnings,
        'note': 'Automated checks catch only some contradictions; a clean result does not validate the model answer.',
    }


def review(output, route_root=None, timeout_s=180):
    """Route a compact run summary through CPU Jev and solve with selected Ollama GPU model(s).

    The generated text is stored as advisory output. It is never fed back to the estimator
    or converted into a control command.
    """
    output = Path(output).resolve()
    route_root = Path(route_root).resolve() if route_root else ROUTE_ROOT.resolve()
    exe = route_root / 'target' / 'debug' / 'jev.exe'
    if not exe.is_file():
        raise FileNotFoundError(
            f'Router executable not found: {exe}. Build it from baseairouting with its project-local Cargo toolchain.'
        )
    evidence = _evidence(output)
    prompt = (
        'You are reviewing one completed visual-inertial SLAM run. Use only numeric/count values in the evidence object. '
        'Return four short sections: Observed (quote exact field names and values), Unknown (missing evidence), '
        'Hypotheses (at most two, clearly tentative), and Next offline check (one replay or calibration check). '
        'Do not introduce any sensor, map, metric, causal claim, or number absent from the evidence. '
        'Do not issue actuator or real-time control commands. If evidence is insufficient, say that plainly.\n\n'
        'SLAM evidence JSON:\n' + json.dumps(evidence, separators=(',', ':'), sort_keys=True)
    )
    completed = subprocess.run(
        [str(exe), 'activity', 'slam_run_review', prompt],
        cwd=route_root,
        capture_output=True,
        text=True,
        encoding='utf-8',
        errors='replace',
        timeout=timeout_s,
        check=False,
    )
    if completed.returncode:
        message = completed.stderr.strip()[-3000:] or completed.stdout.strip()[-3000:]
        raise RuntimeError(f'Local Jev/Ollama route failed ({completed.returncode}): {message}')
    try:
        result = json.loads(completed.stdout)
    except json.JSONDecodeError as exc:
        raise RuntimeError(f'Router stdout was not JSON: {exc}: {completed.stdout[-1000:]}') from exc
    answers = result.get('answers')
    plan = result.get('plan')
    if not isinstance(answers, list) or not answers or not isinstance(plan, dict):
        raise RuntimeError('Router response omitted its plan or model answers')
    if any(int(answer.get('gpu_bytes') or 0) <= 0 for answer in answers):
        raise RuntimeError('Selected model did not report GPU residency; refusing to label this a GPU solve')

    report = {
        'schema_version': 1,
        'kind': 'advisory_only',
        'model_output_is_independently_verified': False,
        'source': 'baseairouting local CPU semantic router + Kompact gate + Ollama GPU generation',
        'safety_boundary': 'Text is for human review; it is not consumed by SLAM or actuator code.',
        'evidence': evidence,
        'answer_audits': [_audit_answer(answer.get('text', ''), evidence) for answer in answers],
        'route_plan': {
            'task_id': plan.get('task_id'),
            'gpu': plan.get('gpu'),
            'timing': plan.get('timing'),
            'selected_models': [
                {k: expert.get(k) for k in ('model', 'score', 'gate_weight', 'device', 'in_vram')}
                for expert in plan.get('active_experts', [])
            ],
            'memory_context': plan.get('memory_context', []),
        },
        'answers': [
            {k: answer.get(k) for k in ('model', 'gate_weight', 'text', 'gpu_bytes', 'latency_ms')}
            for answer in answers
        ],
    }
    destination = output / 'brahm_review.json'
    temporary = output / 'brahm_review.json.tmp'
    temporary.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding='utf-8')
    temporary.replace(destination)
    return destination, report


def learn(output, store, route_root=None, timeout_s=180, run_id=None):
    """Run the CPU/GPU review, then record a non-promoted mental-model episode."""
    review_path, report = review(output, route_root, timeout_s)
    evidence = report["evidence"]
    _, episode = update_mental_model(
        store,
        evidence,
        route_plan=report.get("route_plan"),
        run_id=run_id,
    )
    return review_path, episode, report
