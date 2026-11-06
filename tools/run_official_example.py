"""Run an unchanged pinned DeepSpeedExamples script as a real pytest case."""
import argparse
from contextlib import ExitStack
import hashlib
import json
from pathlib import Path
import sys
import tempfile
from runtime_support import ROOT, execution, finish, prepare_output, write_record

def blob_sha(data):
    return hashlib.sha1(b"blob " + str(len(data)).encode() + b"\0" + data).hexdigest()

def pipeline_parameter_devices(pipe):
    if pipe is None:
        return []
    model = getattr(pipe, "model", None)
    if model is not None:
        modules = [model]
    else:
        pipeline = getattr(pipe, "module", pipe)
        modules = [part for part in pipeline.components.values() if hasattr(part, "parameters")]
    devices = {str(param.device).split(":")[0] for module in modules for param in module.parameters()}
    if not devices:
        raise ValueError("No pipeline parameters found for device verification")
    return sorted(devices)


def example_outputs(torch, outputs):
    if torch.is_tensor(outputs):
        device = str(outputs.device)
        if device.split(":")[0] != "cuda":
            raise ValueError(f"Expected CUDA output tensor, found {device}")
        return {"output_tensor": {"shape": list(outputs.shape), "dtype": str(outputs.dtype), "device": device}}
    if outputs is not None and (not isinstance(outputs, list) or not outputs):
        raise ValueError("Expected a nonempty output list or a CUDA tensor")
    return {"outputs": outputs}


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--backend",choices=("torch","jittor"),required=True)
    parser.add_argument("--device",choices=("cuda",),required=True)
    parser.add_argument("--script",type=Path,required=True)
    parser.add_argument("--examples-root",type=Path,required=True)
    parser.add_argument("--evidence",type=Path,required=True)
    args, script_args=parser.parse_known_args()
    output=prepare_output(args.evidence)
    script=args.script.resolve()
    root=args.examples_root.resolve()
    relative=script.relative_to(root).as_posix()
    lock=json.loads((ROOT/"upstream/examples-lock.json").read_text())
    entry=next(e for e in lock["entries"] if e["path"]==relative)
    actual=blob_sha(script.read_bytes())
    if actual!=entry["object"]:
        raise ValueError("DeepSpeedExamples script differs from pinned blob")
    record={"kind":"official_tests","suite":"selected-example","selected_files":[relative],
        "examples_commit":lock["commit"],"example_blob_sha1":actual,
        "script_args":script_args,"backend":args.backend,"requested_device":args.device,
        "collected":[],"reports":[],"collection_errors":[],"exit_code":1}
    class Evidence:
        def pytest_collection_finish(self,session):
            record["collected"]=[item.nodeid for item in session.items]
        def pytest_collectreport(self,report):
            if report.failed:
                record["collection_errors"].append({"nodeid":report.nodeid,"error":str(report.longrepr)})
        def pytest_runtest_logreport(self,report):
            record["reports"].append({"nodeid":report.nodeid,"when":report.when,
                "outcome":report.outcome,"detail":str(report.longrepr) if report.longrepr else None})
    try:
        with ExitStack() as stack:
            torch,jt,_=execution(args.backend,args.device,stack,record)
            import pytest
            scratch=Path(stack.enter_context(tempfile.TemporaryDirectory(dir=output.parent)))
            result=output.with_suffix(".result.json")
            code=f"""def test_original_script():
    import json, runpy, sys
    from pathlib import Path
    import torch
    script={str(script)!r}
    sys.path.insert(0, str(Path(script).parent))
    sys.argv=[script, *{script_args!r}]
    values=runpy.run_path(script,run_name="__main__")
    pipe=values.get("pipe")
    from run_official_example import example_outputs, pipeline_parameter_devices
    devices=pipeline_parameter_devices(pipe)
    assert not devices or devices==["cuda"], devices
    observed=example_outputs(torch, values.get("outputs"))
    observed["parameter_devices"]=devices
    Path({str(result)!r}).write_text(json.dumps(observed,ensure_ascii=False))
"""
            (scratch/"test_selected_example.py").write_text(code)
            sys.path.insert(0,str(scratch))
            record["exit_code"]=int(pytest.main(["--rootdir",str(scratch),"--confcutdir",str(scratch),
                "-p","no:cacheprovider","-s","-q",str(scratch/"test_selected_example.py")],plugins=[Evidence()]))
            if not record["collected"] or not any(r["when"]=="call" and r["outcome"]=="passed" for r in record["reports"]):
                record["exit_code"]=1
            finish(torch,jt,args.backend,args.device,record)
        if result.exists():
            record["observed"]=json.loads(result.read_text())
        return record["exit_code"]
    except Exception as e:
        record.update(exit_code=1,error_type=type(e).__name__,error=str(e))
        raise
    finally:
        write_record(output,record)

if __name__=="__main__":
    raise SystemExit(main())
