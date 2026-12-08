# Integrating EnMem with VPEvolve (`VPEvolve-OPCShift`)

VPEvolve evolves Optical Proximity Correction (OPC) recipes across Legacy, Poly, and Metal1 windows under a strict commercial Calibre simulation budget. EnMem connects non-invasively to VPEvolve's execution dispatcher (`enmem.integrations.vpevolve_bridge`) and syncs superseded `SkillBank` judgments (`superseded=True`) with Layer-1 replay purging (`active=False`):

```python
from vpevolve.algorithm import VPEvolveEngine
from enmem.integrations import wrap_vpevolve_engine

engine = VPEvolveEngine(root=run_root, spec=spec, budget=budget, runtime=runtime)
gated = wrap_vpevolve_engine(engine, scorer=enmem_router, tau=0.75, mode="active")
report = engine.run()
print(f"Saved Calibre trials: {gated.saved_calibre_calls}")
```

## Building Offline `VPEvolve-GateShift` / `OPCShift` Datasets

```bash
enmem-vpevolve-gateshift \
  --vpevolve-runs-dir /path/to/VPEvolve/data/runs/vpevolve/runs \
  --output-dir data/vpevolve_opcshift
```
