from typing import Any, Dict, List

def safe_list(x: Any) -> List:
    if not x:
        return []
    if isinstance(x, list):
        return x
    return [x]

def unique_list(arr: List[Any]) -> List[Any]:
    seen = set()
    out = []
    for x in arr:
        if x not in seen:
            seen.add(x)
            out.append(x)
    return out

def safe_int(x: Any, default: int = 0) -> int:
    try:
        return int(x)
    except Exception:
        return default

def safe_float(x: Any, default: float = 0.0) -> float:
    try:
        return float(x)
    except Exception:
        return default

def safe_str(x: Any, default: str = "") -> str:
    if x is None:
        return default
    return str(x)

def merge_dict(a: Dict, b: Dict) -> Dict:
    if not isinstance(a, dict):
        return b or {}
    if not isinstance(b, dict):
        return a
    out = dict(a)
    for k, v in b.items():
        if v in [None, "", [], {}]:
            continue
        if isinstance(v, list):
            existing = out.get(k) or []
            if isinstance(existing, list):
                out[k] = unique_list(existing + v)
            else:
                out[k] = v
        elif isinstance(v, dict):
            existing = out.get(k) or {}
            if isinstance(existing, dict):
                out[k] = merge_dict(existing, v)
            else:
                out[k] = v
        elif k == "preference_strength":
            out[k] = max(out.get(k, 0), v)
        else:
            out[k] = v
    return out

def chunk_list(arr: List[Any], size: int) -> List[List[Any]]:
    if not arr or size <= 0:
        return []
    return [arr[i:i + size] for i in range(0, len(arr), size)]