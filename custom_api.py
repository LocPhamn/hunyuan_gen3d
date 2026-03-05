import argparse
import base64
import gc
import os
import tempfile
import traceback
import uuid
from io import BytesIO

import torch
import trimesh
import uvicorn
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from PIL import Image

from hy3dgen.rembg import BackgroundRemover
from hy3dgen.shapegen import Hunyuan3DDiTFlowMatchingPipeline, FloaterRemover, DegenerateFaceRemover, FaceReducer
from hy3dgen.texgen import Hunyuan3DPaintPipeline
from test_3d_object import render_glb

SAVE_DIR = "/home/mq4060/data_aicloud/workspace/loc_p/Grounded-SAM-2/generated_images/3d"


def load_image_from_base64(image):
    return Image.open(BytesIO(base64.b64decode(image)))


def encode_image_file_to_base64(image_path):
    with open(image_path, "rb") as image_file:
        return base64.b64encode(image_file.read()).decode("utf-8")


def has_enough_alpha_pixels(image, min_alpha_pixels=256):
    if image.mode != "RGBA":
        return True
    alpha = image.getchannel("A")
    alpha_data = list(alpha.getdata())
    visible_pixels = sum(1 for value in alpha_data if value > 0)
    return visible_pixels >= min_alpha_pixels


class ModelWorker:
    def __init__(
        self,
        model_path="tencent/Hunyuan3D-2mini",
        tex_model_path="tencent/Hunyuan3D-2",
        subfolder="hunyuan3d-dit-v2-mini-turbo",
        device="cuda",
        enable_tex=False,
    ):
        self.device = device
        self.rembg = BackgroundRemover()

        self.pipeline = Hunyuan3DDiTFlowMatchingPipeline.from_pretrained(
            model_path,
            subfolder=subfolder,
            use_safetensors=True,
            device=device,
        )
        self.pipeline.enable_flashvdm(mc_algo="mc")

        self.enable_tex = enable_tex
        self.pipeline_tex = None
        if enable_tex:
            self.pipeline_tex = Hunyuan3DPaintPipeline.from_pretrained(
                tex_model_path,
                subfolder="hunyuan3d-paint-v2-0-turbo",
            )


    @torch.inference_mode()
    def generate(self, uid, params):
        if "image" not in params:
            raise ValueError("image is required")

        image = load_image_from_base64(params["image"])
        if image.mode == "RGB":
            image = self.rembg(image)
        elif image.mode != "RGBA":
            image = image.convert("RGBA")

        if not has_enough_alpha_pixels(image):
            raise ValueError("image alpha is empty or too small")

        params["image"] = image

        seed = params.get("seed", 1234)
        params["generator"] = torch.Generator(self.device).manual_seed(seed)
        params["octree_resolution"] = params.get("octree_resolution", 128)
        params["num_inference_steps"] = params.get("num_inference_steps", 5)
        params["guidance_scale"] = params.get("guidance_scale", 5.0)
        params["mc_algo"] = "mc"

        mesh_type = params.get("type", "glb")
        save_basename = params.get("save_basename") or str(uid)
        textured_path = None
        with tempfile.NamedTemporaryFile(suffix=f".{mesh_type}", delete=False) as temp_file:
            mesh = self.pipeline(**params)[0]
            mesh.export(temp_file.name)
            mesh = trimesh.load(temp_file.name)
            save_path = os.path.join(SAVE_DIR, f"{save_basename}.{mesh_type}")
            mesh.export(save_path)

        if params.get("texture", True):
            if self.pipeline_tex is None:
                self.pipeline_tex = Hunyuan3DPaintPipeline.from_pretrained(
                    "tencent/Hunyuan3D-2",
                    subfolder="hunyuan3d-paint-v2-0-turbo",
                )
            textured_mesh = self.pipeline_tex(mesh, image=[image])
            textured_path = os.path.join(
                SAVE_DIR,
                f"textured_{save_basename}.{mesh_type}",
            )
            textured_mesh.export(textured_path)

        # Giải phóng VRAM sau khi gen xong, giữ nguyên model weights
        gc.collect()
        torch.cuda.empty_cache()
        return save_path, textured_path, uid


app = FastAPI()


@app.get("/health")
async def health():
    return {"status": "ok"}


@app.post("/generate_view")
async def generate_view(request: Request):
    
    our_dir = SAVE_DIR
    params = await request.json()
    
    image_path = params.get("image_path")
    if not image_path or not os.path.exists(image_path):
        return JSONResponse({"error": "image_path not found"}, status_code=400)

    image_name = params.get("image_name")
    if image_name:
        image_basename = os.path.splitext(os.path.basename(image_name))[0]
    else:
        image_basename = os.path.splitext(os.path.basename(image_path))[0]

    textured_path = os.path.join(our_dir, f"textured_{image_basename}.glb")
    yaw_deg = float(params.get("yaw_deg", 0))
    pitch_deg = float(params.get("pitch_deg", 0))
    img_size = int(params.get("img_size", 1024))
    reference_yaw_offset = float(params.get("reference_yaw_offset", 90))
    
    if os.path.exists(textured_path):
        render_path = os.path.join(our_dir, f"{image_basename}_view.png")
        render_target = textured_path
        render_glb(
            render_target,
            render_path,
            yaw_deg=yaw_deg,
            pitch_deg=pitch_deg,
            img_size=img_size,
        )
        response = {
            "uid": str(uuid.uuid4()),
            "glb_path": textured_path,
            "textured_glb_path": textured_path,
            "render_path": render_path,
        }
        return JSONResponse(response, status_code=200)

    uid = uuid.uuid4()
    try:
        base64_image = encode_image_file_to_base64(image_path)
        generate_params = {
            "image": base64_image,
            "type": params.get("type", "glb"),
            "save_basename": image_basename,
            "seed": params.get("seed", 1234),
            "octree_resolution": params.get("octree_resolution", 128),
            "num_inference_steps": params.get("num_inference_steps", 5),
            "guidance_scale": params.get("guidance_scale", 5.0),
            "texture": params.get("texture", True),
            "face_count": params.get("face_count", 40000),
        }
        file_path, textured_path, uid = worker.generate(uid, generate_params)

        render_path = os.path.join(SAVE_DIR, f"{image_basename}_view.png")
        render_target = textured_path or file_path
        render_glb(
            render_target,
            render_path,
            yaw_deg=yaw_deg,
            pitch_deg=pitch_deg,
            img_size=img_size,
        )
        # Giải phóng VRAM fragment sau mỗi ảnh (không unload model weights)
        gc.collect()
        torch.cuda.empty_cache()

        response = {
            "uid": str(uid),
            "glb_path": file_path,
            "textured_glb_path": textured_path,
            "render_path": render_path,
        }
        return JSONResponse(response, status_code=200)
    except ValueError as exc:
        return JSONResponse({"error": str(exc)}, status_code=400)
    except Exception as exc:
        traceback.print_exc()
        return JSONResponse({"error": str(exc)}, status_code=500)


if __name__ == "__main__":
    os.makedirs(SAVE_DIR, exist_ok=True)
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", type=str, default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--model_path", type=str, default="tencent/Hunyuan3D-2mini")
    parser.add_argument("--tex_model_path", type=str, default="tencent/Hunyuan3D-2")
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--enable_tex", action="store_true")
    args = parser.parse_args()

    worker = ModelWorker(
        model_path=args.model_path,
        tex_model_path=args.tex_model_path,
        device=args.device,
        enable_tex=args.enable_tex,
    )
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")
