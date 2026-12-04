"""
scripts/04_modelado.py
Punto de entrada CLI para ejecutar la reproducción histórica y la evaluación temporal de Fase 4.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.modelado import evaluate_historical_baseline, run_temporal_evaluation  # noqa: E402


def main() -> None:
    datos_path = ROOT / "datos"
    hist = evaluate_historical_baseline(datos_path)
    temp = run_temporal_evaluation(datos_path)
    summary = {
        "historico": hist,
        "temporal": {
            k: v
            for k, v in temp.items()
            if k not in {"preprocesador_final", "modelo_final", "train_df", "test_df"}
        },
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
