import modal
from pathlib import Path
BASE=Path(__file__).resolve().parent
app=modal.App("page-entrokv-targeted-path-a")
vol=modal.Volume.from_name("page-entrokv-experiments",create_if_missing=False)
image=(modal.Image.debian_slim(python_version="3.11")
    .pip_install("torch==2.5.1","transformers==4.49.0","accelerate>=1.0.0","huggingface_hub>=0.26.0","numpy","rouge","fuzzywuzzy","python-Levenshtein")
    .pip_install("jieba==0.42.1","fuzzywuzzy==0.18.0","python-Levenshtein==0.25.1","rouge==1.0.1")
    .add_local_file(BASE/"replay.py","/work/replay.py")
    .add_local_file(BASE/"manifest_320.jsonl","/work/manifest_320.jsonl")
    .add_local_dir(BASE/"official","/work/official")
    .add_local_dir(BASE/"original_runners","/work/original_runners"))
SNAPSHOTS={
    "qwen": "models--Qwen--Qwen2.5-7B-Instruct/snapshots/a09a35458c702b33eeacc393d103063234e8bc28",
    "llama":"models--meta-llama--Llama-3.1-8B-Instruct/snapshots/0e9e39f249a16976918f6564b8830bc894c89659",
}
@app.function(image=image,gpu="L40S",cpu=2,memory=16384,timeout=480,startup_timeout=480,retries=0,max_containers=1,volumes={"/cached":vol.with_mount_options(read_only=True)})
def rerun(model: str):
    import subprocess,os,sys
    from pathlib import Path
    assert model in SNAPSHOTS
    root=Path("/cached/hf/hub")
    data=root/"datasets--zai-org--LongBench/snapshots/5e628be450b7e67fb7ae6e201bd6d8f7056f7672/data.zip"
    snapshot=root/SNAPSHOTS[model]
    output=Path("/tmp/path_a_"+model+".private.jsonl")
    env=dict(os.environ,HF_HUB_OFFLINE="1",TRANSFORMERS_OFFLINE="1",PYTHONUNBUFFERED="1")
    command=[sys.executable,"/work/replay.py","--model",model,"--model-snapshot",str(snapshot),"--data-zip",str(data),"--output",str(output)]
    subprocess.run(command,check=True,env=env)
    return output.read_bytes()
@app.local_entrypoint()
def main(model: str):
    assert model in SNAPSHOTS
    target=BASE/(model+".private.jsonl")
    assert not target.exists()
    result=rerun.remote(model)
    with target.open("xb") as f:f.write(result)
    print("SAVED",len(result),"bytes",target)
