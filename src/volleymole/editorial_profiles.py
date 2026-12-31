"""Reusable type roles and performance directions, without match-specific copy."""
import math

SUMI_TYPOGRAPHY = {
    'profile': 'sumi_brush_kai',
    'headline_font': 'MaShanZheng-Regular.ttf',
    'supporting_font': 'ukai.ttc',
    'headline_scope': 'large Chinese card and scene headings',
    'supporting_scope': 'secondary titles, ranks, dates, wordmark, teaser and replay captions',
    'fallback': 'traditional fonts only; never substitute a sans face',
}

NARRATION_DEFAULTS = {
    'enabled': True, 'profile': 'passionate_humorous', 'backend': 'qwen3_local',
    'speaker': 'Vivian', 'delivery': 'courtside', 'language': 'Chinese', 'rms_db': -18.5,
    'action_rms_db': -17.5, 'duck_db': -10, 'max_tempo': 1.08, 'gap_sec': .12,
}
PHASES = ('intro', 'title', 'setup', 'action', 'replay')
PERFORMANCE = {
    'highlights': {
        'intro': '热情开场，像球友兴致勃勃地邀请大家看球。明亮有精神，结尾向上扬。',
        'title': '有精神的体育榜单报幕，短促利落，重读排名和最后的关键词。',
        'setup': '带期待的现场解说，前半句放松，结尾稍微吊起胃口，给关键动作蓄势。',
        'action': '兴奋的现场排球解说，动作发生时明显惊喜，短句有爆发力，重音突出，情绪有起伏。',
        'replay': '带笑意回味精彩动作，赞叹和幽默交替，包袱之前短暂停顿，结尾自然落下。',
    },
    'bloopers': {
        'intro': '笑着开场，热闹轻松，像一个会讲段子的球友，语调活泼。',
        'title': '带笑意的趣味榜单报幕，先报排名，再略停半拍揭晓有趣的名字。',
        'setup': '像讲趣事一样卖个关子，前半句轻一点，后半句带着憋笑的期待。',
        'action': '诙谐生动的球场解说，前半句跟着动作走，转折处惊讶，最后抖包袱，带笑意。',
        'replay': '像朋友之间善意打趣，铺垫自然，包袱前停半拍，最后有会心一笑的感觉。',
    },
}

COURTSIDE = {
    'highlights': {
        'intro': '开场就把观众带到球场，明亮有冲劲，语速偏快，句尾上扬。',
        'title': '快速报出排名，短暂停顿，抬高音调重读球名，收尾干脆。',
        'setup': '中音起句，跟着来球快速连读，尾音轻轻上挑，给下一句蓄势。',
        'action': '语速快，一口气紧跟球路，激情澎湃，动作瞬间惊喜地拔高音调，重音短促有力。',
        'replay': '语速稍收，带着兴奋和笑意回味，重读刚才最不可思议的细节，句尾自然落下。',
    },
    'bloopers': {
        'intro': '带笑开场，语速轻快，音调跳跃，像招呼球友来看热闹。',
        'title': '轻快报出排名，停一拍，再带着笑意揭晓球名。',
        'setup': '先一本正经地快速跟球，后半句轻轻扬起，带点憋笑的期待。',
        'action': '活泼诙谐，快速跟上动作，意外发生时突然扬起音调，包袱前停半拍，笑着落下最后几个字。',
        'replay': '放松一点，像在跟球友开玩笑，包袱前停半拍，带着笑意轻巧收尾。',
    },
}

# A small pitch-preserving adjustment, applied once together with window fitting.
COURTSIDE_TEMPO = {
    'highlights': {'intro': 1.04, 'title': 1.04, 'setup': 1.03, 'action': 1.07},
    'bloopers': {'intro': 1.04, 'title': 1.03, 'setup': 1.03, 'action': 1.04},
}


def validate_typography(value, options=None):
    if not isinstance(value, dict) or set(value) - {'profile'}:
        raise ValueError('typography 只接受 profile')
    if value and value.get('profile') != SUMI_TYPOGRAPHY['profile']:
        raise ValueError('typography.profile 目前支持 sumi_brush_kai')
    if value and options is not None and not (
            options.get('design_suite') == 'sumi'
            or options.get('design_suite', 'custom') == 'custom'
            and str(options.get('title_template', '')).startswith('sumi-')):
        raise ValueError('sumi_brush_kai 须配合水墨套装或 sumi 标题模板')
    return value


def validate_narration(value):
    if not isinstance(value, dict) or set(value) - set(NARRATION_DEFAULTS):
        raise ValueError('narration 含不支持的字段；模型路径和设备请在配音命令中指定')
    for key in ('profile', 'backend', 'language'):
        if key in value and value[key] != NARRATION_DEFAULTS[key]:
            raise ValueError(f'narration.{key} 当前只支持 {NARRATION_DEFAULTS[key]}')
    if 'enabled' in value and type(value['enabled']) is not bool:
        raise ValueError('narration.enabled 必须为布尔值')
    if 'speaker' in value and value['speaker'] not in ('Dylan', 'Uncle_Fu', 'Vivian', 'Serena', 'Eric'):
        raise ValueError('narration.speaker 不是支持的中文预置音色')
    if 'delivery' in value and value['delivery'] not in ('courtside', 'standard'):
        raise ValueError('narration.delivery 只支持 courtside 或 standard')
    for key,low,high in (('rms_db',-36,-14),('action_rms_db',-36,-14),
                         ('duck_db',-12,0),('max_tempo',1,1.08),('gap_sec',.08,1)):
        if key in value and (type(value[key]) not in (int,float)
                             or not math.isfinite(value[key]) or not low <= value[key] <= high):
            raise ValueError(f'narration.{key} 必须在 {low}–{high} 之间')
    return value


def narration_settings(value=None):
    return {**NARRATION_DEFAULTS, **validate_narration({} if value is None else value)}


def performance_direction(collection, phase, extra='', *, delivery='courtside'):
    if collection not in PERFORMANCE or phase not in PHASES:
        raise ValueError('未知榜单或解说环节')
    if delivery == 'courtside':
        return ('普通话体育直播，' + COURTSIDE[collection][phase]
                + extra + '吐字清晰，停顿短，不拖音。只读文案。')
    if delivery != 'standard':
        raise ValueError('未知解说节奏')
    # Keep the original directions byte-for-byte for reviewed plans and cached audio.
    return ('用清晰自然的普通话，像现场解说和熟悉的球友一起看比赛。'
            + PERFORMANCE[collection][phase] + extra
            + '语速适中、吐字完整。只朗读文案，不额外加词；有强弱和停顿，不全程喊叫。')
