"""Source-local event facts and deterministic, independently scored collections."""
import copy
import math
import re

WEIGHTS = {
    'highlights': {'action_value': .40, 'attack_defense': .30, 'difficulty_change': .15,
                   'motion_intensity': .05, 'related_reaction': .10},
    'bloopers': {'unexpected_contrast': .25, 'related_laughter': .40,
                 'narrative': .20, 'player_reaction': .15},
}
DIMENSIONS = tuple(k for group in WEIGHTS.values() for k in group)
PREFERENCES = {
    'highlights': {'spike_bonus': 12, 'long_rally_bonus': 10,
                   'long_rally_start_sec': 12, 'long_rally_full_sec': 35},
    'bloopers': {},
}


def number(value, low, high):
    # Check bounds before converting an arbitrary JSON integer to a C double.
    return type(value) in (int, float) and low <= value <= high and math.isfinite(value)


def windows(duration, length=24., overlap=4.):
    if not number(duration, .001, 1e8) or not 0 <= overlap < length:
        raise ValueError('无效分块参数')
    start = 0.
    while start < duration:
        end = min(duration, start+length)
        yield (start, end)
        if end == duration: break
        start = end-overlap


def validate_events(data, evidence, start, end):
    if not isinstance(data, dict) or set(data) != {'events'} or not isinstance(data['events'], list):
        raise ValueError('事件响应必须包含 events 数组')
    if len(data['events']) > 30:
        raise ValueError('单块事件过多')
    known = {e['id']: e for e in evidence}
    def references(ids, required=False):
        if not isinstance(ids, list) or (required and not ids) or any(not isinstance(i, str) or i not in known for i in ids):
            raise ValueError('事件引用了不存在的证据')
    for event in data['events']:
        required = {'event_type', 'start_sec', 'end_sec', 'clip_start_sec', 'clip_end_sec', 'peak_sec',
            'observations', 'aftermath', 'reactions', 'dimensions', 'uncertainty', 'title',
            'confidence', 'is_rally', 'boundary_complete', 'injury_suspected', 'laughter_linked'}
        if not isinstance(event, dict) or set(event) != required:
            raise ValueError('事件字段不完整')
        for key in ('start_sec', 'end_sec', 'clip_start_sec', 'clip_end_sec', 'peak_sec'):
            if not number(event[key], start, end): raise ValueError('事件时间越过已观察上下文')
        if not start <= event['clip_start_sec'] <= event['start_sec'] < event['end_sec'] <= event['clip_end_sec'] <= end:
            raise ValueError('事件剪辑边界裁断过程')
        if not event['start_sec'] <= event['peak_sec'] <= event['end_sec']:
            raise ValueError('回放峰值不属于事件')
        if not number(event['confidence'], 0, 1): raise ValueError('无效事件置信度')
        for key in ('is_rally', 'boundary_complete', 'injury_suspected', 'laughter_linked'):
            if event[key] is not None and type(event[key]) is not bool: raise ValueError('状态必须为布尔或未知')
        for key, limit in (('event_type', 80), ('title', 40), ('uncertainty', 800)):
            if not isinstance(event[key], str) or not event[key].strip() or len(event[key]) > limit or any(ord(c)<32 for c in event[key]):
                raise ValueError('无效事件说明')
        facts = []
        for key in ('observations', 'aftermath', 'reactions'):
            if not isinstance(event[key], list): raise ValueError('事实必须为数组')
            for fact in event[key]:
                if not isinstance(fact, dict) or set(fact) != {'text', 'time_sec', 'evidence_ids'}:
                    raise ValueError('事实必须带时间和原始证据')
                if not isinstance(fact['text'], str) or not 0 < len(fact['text']) <= 500:
                    raise ValueError('无效事实描述')
                if not number(fact['time_sec'], event['clip_start_sec'], event['clip_end_sec']):
                    raise ValueError('事实不在事件上下文内')
                references(fact['evidence_ids'], True)
                for ref in fact['evidence_ids']:
                    raw = known[ref]
                    if not raw['start_sec']-1 <= fact['time_sec'] <= raw['end_sec']+1:
                        raise ValueError('事实时间与证据不对应')
                facts.append(fact)
        if not event['observations']: raise ValueError('事件没有直接观察')
        cited = {i for f in facts for i in f['evidence_ids']}
        if not any(known[i]['kind'] == 'frame' for i in cited): raise ValueError('事件缺少画面证据')
        if set(event['dimensions']) != set(DIMENSIONS): raise ValueError('双榜维度不完整')
        for key, score in event['dimensions'].items():
            if not isinstance(score, dict) or set(score) != {'value', 'evidence_ids'}:
                raise ValueError('维度必须带证据')
            references(score['evidence_ids'], score['value'] is not None)
            if score['value'] is not None and not number(score['value'], 0, 4): raise ValueError('量表范围为 0–4 或未知')
            if any(i not in cited for i in score['evidence_ids']): raise ValueError('评分必须基于已提取事实')
            if key == 'related_laughter' and score['value'] is not None:
                kinds = {known[i]['kind'] for i in score['evidence_ids']}
                if not kinds.intersection({'audio', 'sound_event'}):
                    raise ValueError('笑声评分缺少音画关联')
                if score['value'] > 0 and (event['laughter_linked'] is not True or 'frame' not in kinds):
                    raise ValueError('笑声评分缺少音画关联')
            if key == 'motion_intensity' and score['value'] is not None:
                if not any(known[i]['kind'] == 'local_motion' and known[i].get('measured') is True for i in score['evidence_ids']):
                    raise ValueError('运动强度缺少可靠相机补偿测量')
    return data['events']


def merge_events(events):
    """Merge duplicate observations, never add scores or treat reviews as evidence."""
    merged = []
    for event in sorted(events, key=lambda e: (e['source_id'], e['start_sec'], e['end_sec'])):
        duplicate = next((e for e in reversed(merged) if e['source_id'] == event['source_id']
            and e['event_type'] == event['event_type'] and abs(e['peak_sec']-event['peak_sec']) <= 2
            and max(0, min(e['end_sec'], event['end_sec'])-max(e['start_sec'], event['start_sec']))
                / min(e['end_sec']-e['start_sec'], event['end_sec']-event['start_sec']) >= .6), None)
        if duplicate is None:
            merged.append(copy.deepcopy(event)); continue
        origins = sorted(set(duplicate.get('origins', [])+event.get('origins', [])))
        if (event.get('review_status') == 'reviewed', event['boundary_complete'] is True, event['confidence']) > (duplicate.get('review_status') == 'reviewed', duplicate['boundary_complete'] is True, duplicate['confidence']):
            merged[merged.index(duplicate)] = duplicate = copy.deepcopy(event)
        duplicate['origins'] = origins
    for i, e in enumerate(merged, 1): e['event_id'] = f'event_{i:05d}'
    return merged


def selection_preferences(collection, overrides=None):
    defaults = PREFERENCES[collection]
    if overrides is not None and (not isinstance(overrides, dict) or set(overrides)-set(defaults)):
        raise ValueError('未知事件选球偏好')
    preferences = {**defaults, **(overrides or {})}
    if any(not number(value, 0, 3600 if key.endswith('_sec') else 100)
           for key, value in preferences.items()):
        raise ValueError('事件选球偏好必须为范围内的有限数值')
    if collection == 'highlights' and preferences['long_rally_full_sec'] <= preferences['long_rally_start_sec']:
        raise ValueError('长回合满分时长必须大于起始时长')
    return preferences


def event_categories(event):
    """Use event types and cited observations, never editorial titles or reactions."""
    texts = [event.get('event_type', '')]
    texts += [f['text'] for f in event.get('observations', []) if f.get('evidence_ids')]
    spike = serve_error = False
    for text in texts:
        uncertain = re.search(r'疑似|可能|无法确认|未能确认|不确定|看不清|(?:^|[\s_])(?:possible|suspected|uncertain|unconfirmed)(?:[\s_]|$)', text, re.I)
        normalized = text.lower().replace('-', '_').replace(' ', '_')
        negated_spike = re.search(r'(?:未见|没有|并未|未发生|不是).{0,4}(?:扣球|扣杀|重扣|强攻)|(?:^|_)(?:no|not)_(?:a_)?(?:spike|smash)', normalized)
        if not uncertain and not negated_spike:
            spike |= bool(re.search(r'\b(?:spike|smash)\b|(?:^|_)(?:spike|smash)(?:_|$)|扣球|扣杀|重扣|强攻', normalized))
        # A serve reception error is a receiving error, not a serving error.
        if re.search(r'receiv|reception|接发|(?:不是|并非|没有)(?:发球失误)|(?:^|_)(?:no|not)_(?:a_)?(?:serve|service)', normalized):
            continue
        serve_error |= bool(re.search(
            r'(?:serve|service)_(?:error|fault|miss|fail|out|into_net)|(?:failed|missed|faulty)_(?:serve|service)|发球(?:直接|结果|时|后|球)?(?:失误|失败|下网|出界|不过网|未过网|没过网|没有过网|打到队友|误伤)', normalized))
    return {'spike': spike and not serve_error, 'serve_error': serve_error}


def score_event(event, collection, weights=None, preferences=None):
    weights = WEIGHTS[collection] if weights is None else weights
    if not isinstance(weights, dict) or set(weights) != set(WEIGHTS[collection]) or any(not number(w, 0, 1) for w in weights.values()) or abs(sum(weights.values())-1) > 1e-6:
        raise ValueError('评分权重必须覆盖该榜维度且总和为 1')
    observed = {k: event['dimensions'][k]['value'] for k in weights if event['dimensions'][k]['value'] is not None}
    coverage = sum(weights[k] for k in observed)
    base = 25*sum(weights[k]*v for k, v in observed.items())/coverage if coverage else None
    preferences = selection_preferences(collection, preferences)
    categories = event_categories(event)
    adjustments = {}
    if collection == 'highlights':
        action = observed.get('action_value', 0)
        defense = observed.get('attack_defense', 0)
        if categories['spike'] and action >= 3 and defense >= 2:
            adjustments['exciting_spike'] = preferences['spike_bonus']*(action-2)/2
        duration = event.get('end_sec', 0)-event.get('start_sec', 0)
        # Rendering may expand a clip to a locally detected rally. That does
        # not increase the duration actually observed by the semantic model.
        duration = min(duration, event.get('ranking_duration_sec', duration))
        if event.get('is_rally') is True and event.get('boundary_complete') is True and defense >= 2:
            fraction = max(0., min(1., (duration-preferences['long_rally_start_sec'])/
                (preferences['long_rally_full_sec']-preferences['long_rally_start_sec'])))
            if fraction:
                adjustments['long_rally'] = preferences['long_rally_bonus']*fraction*defense/4
    return {'score': round(max(0., min(100., base+sum(adjustments.values()))), 3) if base is not None else None,
        'base_score': round(base, 3) if base is not None else None,
        'preference_adjustments': {k: round(v, 3) for k, v in adjustments.items()},
        'categories': categories,
        'exclusion_reasons': ['serve_error'] if collection == 'bloopers' and categories['serve_error'] else [],
        'observed_weight': round(coverage, 6), 'unknown_dimensions': [k for k in weights if k not in observed],
        'weights': weights, 'dimensions': {k: event['dimensions'][k] for k in weights}}


def select_events(events, collection, count, weights=None, threshold=55., preferences=None):
    if type(count) is not int or count < 1 or not number(threshold, 0, 100): raise ValueError('无效入选数量或评分阈值')
    preferences = selection_preferences(collection, preferences)
    pool = []
    for event in events:
        result = score_event(event, collection, weights, preferences)
        if result['exclusion_reasons']: continue
        if result['score'] is None or result['observed_weight'] < .6 or min(result['base_score'], result['score']) < threshold: continue
        if event['boundary_complete'] is not True: continue
        if collection == 'highlights' and event['is_rally'] is not True: continue
        if collection == 'bloopers':
            if event['injury_suspected'] is not False: continue
            if (event['dimensions']['narrative']['value'] or 0) < 2: continue
            # An attack/coordination error can be funny when the actual
            # audience reaction is linked to it. A sound peak alone is not that
            # link; preserve the visual-contrast path for quiet matches.
            linked_laughter=(event.get('laughter_linked') is True and
                             (event['dimensions']['related_laughter']['value'] or 0)>=2)
            if not linked_laughter and (event['dimensions']['unexpected_contrast']['value'] or 0)<2: continue
        pool.append((event, result))
    pool.sort(key=lambda pair: (-pair[1]['score'], -pair[1]['observed_weight'], pair[0]['source_id'], pair[0]['start_sec']))
    selected = []
    for event, result in pool:
        if any(event['source_id'] == s['source_id'] and max(event['clip_start_sec'], s['clip_start_sec']) <
               min(event['clip_end_sec'], s['clip_end_sec']) for s, _ in selected): continue
        selected.append((event, {**result, 'selection_score': result['score']}))
        if len(selected) == count: break
    return selected
