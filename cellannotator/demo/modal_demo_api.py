"""Live CellAnnotator demo API on Modal for the Lovable site: a CPU web front with CORS, and one H100 that serves
grpo-wc-v4/checkpoint-54 from the halo-v3 volume of the Modal environment exp-dec8, mounted read only, with the vLLM
flags of score_model.py (the eval_command) and the network blocked, and answers through annotation.py with the hybrid
search_cl the model was trained and scored with. Both scale to zero after 60 idle seconds,
and at most one container of each runs.

    GET  /health                                  {"status": "ok", "model": ...}
    POST /annotate {"tissue", "markers", "mode"}   the answer, or 202 with a job id while a cold GPU starts
    GET  /jobs/{job_id}                           that job's answer, or 202 while it runs

    modal deploy -m cellannotator.demo.modal_demo_api
"""

import re
from pathlib import Path

import modal

from ..eval import score_model
from . import annotation

HF_MODEL = "abdelrahmanmagdii/cellannotator-gpt-oss-20b-halo"
RUNS = "/mnt/v3"
CHECKPOINT = f"{RUNS}/checkpoints/cellannotator-lora-grpo-wc-v4/checkpoint-54"
SERVED_NAME = "cellannotator-gpt-oss-20b-halo"
PORT = 8000
# A Modal web request lasts at most 150 s, so /annotate waits less and hands a longer job over to /jobs.
WAIT_SECONDS = 110
POLL_SECONDS = 25
JOB_ID = re.compile(r"fc-[A-Za-z0-9]{10,40}")
SOURCES = ("cellannotator/eval", "cellannotator/demo", "jinja-templates/gpt-oss")

app = modal.App("cellannotator-demo", include_source=False)


def with_sources(image: modal.Image) -> modal.Image:
    """The image with the eval and demo code and the chat template at their checkout paths under /root."""
    if modal.is_local():
        repo = Path(__file__).resolve().parents[2]
        for part in SOURCES:
            image = image.add_local_dir(repo / part, f"/root/{part}", ignore=["**/__pycache__", "**/tests"])
    return image


# The image of modal_serve_eval.py, which measured every reported number; the Modal client is there for Modal only.
gpu_image = with_sources(
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0")
    .entrypoint([])
    .run_commands(
        'command -v python || ln -s "$(command -v python3)" /usr/local/bin/python',
        f"python3 -m pip install --no-cache-dir 'modal=={modal.__version__}'",
    )
    .env({"VLLM_SERVER_DEV_MODE": "0", "HF_HUB_OFFLINE": "1", "HF_HOME": "/tmp/hf"})
)
web_image = with_sources(modal.Image.debian_slim(python_version="3.12").pip_install("fastapi==0.115.12"))
volume = modal.Volume.from_name("halo-v3", environment_name="exp-dec8", version=2)

with web_image.imports():
    from fastapi import FastAPI, Request
    from fastapi.middleware.cors import CORSMiddleware
    from fastapi.responses import JSONResponse


@app.cls(
    image=gpu_image,
    gpu="H100",
    volumes={RUNS: volume.read_only()},
    timeout=600,
    startup_timeout=1200,
    scaledown_window=60,
    max_containers=1,
    block_network=True,
)
@modal.concurrent(max_inputs=4)
class Annotator:
    @modal.enter()
    def start(self) -> None:
        self.server = score_model.start_server(CHECKPOINT, SERVED_NAME, PORT)

    @modal.method()
    def annotate(self, tissue: str, markers: list[str], mode: str) -> dict:
        answer = annotation.annotate(f"http://localhost:{PORT}/v1", SERVED_NAME, tissue, markers, mode)
        return {"model": HF_MODEL, **answer}

    @modal.exit()
    def stop(self) -> None:
        score_model.stop_server(self.server)


async def outcome(call: modal.FunctionCall, wait: float) -> "JSONResponse":
    """The job's answer, 202 with its id while it runs, or an error status."""
    try:
        return JSONResponse(await call.get.aio(timeout=wait))
    except modal.exception.OutputExpiredError:
        return JSONResponse({"error": "this job's answer has expired; send the request again"}, status_code=410)
    except (TimeoutError, modal.exception.TimeoutError):  # get.aio's wait running out raises the built-in one
        pending = {
            "status": "pending",
            "job_id": call.object_id,
            "poll": f"/jobs/{call.object_id}",
            "retry_after_s": 10,
            "message": "The GPU is starting (about four minutes from cold) or busy; poll this job for the answer.",
        }
        return JSONResponse(pending, status_code=202, headers={"Retry-After": "10"})
    except modal.exception.NotFoundError:
        return JSONResponse({"error": "no such job"}, status_code=404)
    except Exception as error:  # the GPU side raised: report it as JSON, which carries the CORS headers
        return JSONResponse({"error": f"{type(error).__name__}: {error}"}, status_code=502)


@app.function(image=web_image, timeout=300, scaledown_window=60, max_containers=1)
@modal.concurrent(max_inputs=32)
@modal.asgi_app(label="cellannotator-demo")
def web() -> "FastAPI":
    api = FastAPI(title="CellAnnotator demo", docs_url=None, redoc_url=None, openapi_url=None)
    api.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["GET", "POST"], allow_headers=["*"])

    @api.get("/health")
    async def health() -> dict:
        return {"status": "ok", "model": HF_MODEL}

    @api.post("/annotate")
    async def annotate(request: Request) -> JSONResponse:
        try:
            tissue, markers, mode = annotation.validate(await request.json())
        except ValueError as error:
            return JSONResponse({"error": str(error)}, status_code=422)
        call = await Annotator().annotate.spawn.aio(tissue, markers, mode)
        return await outcome(call, WAIT_SECONDS)

    @api.get("/jobs/{job_id}")
    async def job(job_id: str) -> JSONResponse:
        if not JOB_ID.fullmatch(job_id):
            return JSONResponse({"error": "no such job"}, status_code=404)
        return await outcome(modal.FunctionCall.from_id(job_id), POLL_SECONDS)

    return api
