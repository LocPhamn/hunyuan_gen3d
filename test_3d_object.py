# fast_shape_gen_multiview
import time
import numpy as np
import cv2
import torch
from PIL import Image
import trimesh
import pyrender
from PIL import Image
import random


from hy3dgen.texgen import Hunyuan3DPaintPipeline
from hy3dgen.rembg import BackgroundRemover
from hy3dgen.shapegen import Hunyuan3DDiTFlowMatchingPipeline

import os
os.environ['PYOPENGL_PLATFORM'] = 'egl'

def detect_car_front_direction_bbox(mesh):
    bounds = mesh.bounds
    extents = bounds[1] - bounds[0]
    length_x = extents[0]
    length_z = extents[2]
    if length_x > length_z:
        return 90.0
    return 0.0


MAX_FACES_FOR_RENDER = 80000


def _load_trimesh(glb_path):
    loaded = trimesh.load(glb_path, force='scene')
    if isinstance(loaded, trimesh.Scene):
        geometries = list(loaded.geometry.values())
        if not geometries:
            raise ValueError("Scene không chứa geometry nào")
        if len(geometries) == 1:
            mesh = geometries[0]
        else:
            mesh = trimesh.util.concatenate(geometries)
    elif isinstance(loaded, trimesh.Trimesh):
        mesh = loaded
    else:
        raise ValueError(f"Kiểu mesh không hỗ trợ: {type(loaded)}")
    if mesh.is_empty or len(mesh.faces) == 0:
        raise ValueError("Mesh rỗng sau khi load")
    return mesh

def gen_3d_shape_multiview(image_path, out_folder, pipeline=None):
    base_name = os.path.basename(image_path).split('.')[0]

    image = Image.open(image_path)
    if image.mode == 'RGB':
        rembg = BackgroundRemover()
        image = rembg(image)
    elif image.mode == 'RGBA':
        pass
    else:
        image = image.convert("RGBA")

    images = {"front": image}

    device = 'cuda' if torch.cuda.is_available() else 'cpu'

    if pipeline is None:
        print("Loading shape pipeline...")
        pipeline = Hunyuan3DDiTFlowMatchingPipeline.from_pretrained(
            'tencent/Hunyuan3D-2mv',
            subfolder='hunyuan3d-dit-v2-mv-turbo',
            variant='fp16',
        )
        pipeline.enable_flashvdm()

    start_time = time.time()
    mesh = pipeline(
        image=images,
        num_inference_steps=5,
        octree_resolution=380,
        num_chunks=20000,
        generator=torch.manual_seed(12345),
        output_type='trimesh'
    )[0]
    print("--- %s seconds ---" % (time.time() - start_time))
    mesh.export(f'{out_folder}/{base_name}.glb')
    return pipeline


def put_texture_on_3d_object(image_path, object_3d_path, out_folder, pipeline=None):
    base_name = os.path.basename(image_path).split('.')[0]

    image = Image.open(image_path)
    if image.mode == 'RGB':
        rembg = BackgroundRemover()
        image = rembg(image)
    images = [image]

    device = 'cuda' if torch.cuda.is_available() else 'cpu'

    if pipeline is None:
        print("Loading texture pipeline...")
        pipeline = Hunyuan3DPaintPipeline.from_pretrained(
            'tencent/Hunyuan3D-2',
            subfolder='hunyuan3d-paint-v2-0-turbo',
        )

    mesh = _load_trimesh(object_3d_path)
    mesh = pipeline(mesh, image=images)
    mesh.export(f'{out_folder}/textured_{base_name}.glb')
    return pipeline

# Hàm tạo rotation matrix
def rotation_matrix(yaw_deg, pitch_deg):
    yaw = np.radians(yaw_deg)
    pitch = np.radians(pitch_deg)

    Ry = np.array([
        [np.cos(yaw), 0, np.sin(yaw), 0],
        [0, 1, 0, 0],
        [-np.sin(yaw), 0, np.cos(yaw), 0],
        [0,0,0,1]
    ])

    Rx = np.array([
        [1,0,0,0],
        [0,np.cos(pitch),-np.sin(pitch),0],
        [0,np.sin(pitch), np.cos(pitch),0],
        [0,0,0,1]
    ])

    return Ry @ Rx

def render_glb(
    glb_path,
    out_path,
    yaw_deg=0,
    pitch_deg=0,
    img_size=1024,
    convert_alpha=True,
    alpha_bg_color=(255, 255, 255),
    alpha_threshold=30,
    alpha_out_path=None,
):
    tm = trimesh.load(glb_path)
    scene = pyrender.Scene()

    rot = rotation_matrix(yaw_deg, pitch_deg)

    if isinstance(tm, trimesh.Scene):
        for geom in tm.geometry.values():
            geom.apply_transform(rot)
            mesh = pyrender.Mesh.from_trimesh(geom, smooth=False)
            scene.add(mesh)
    else:
        tm.apply_transform(rot)
        mesh = pyrender.Mesh.from_trimesh(tm)
        scene.add(mesh)

    # Camera
    camera = pyrender.PerspectiveCamera(yfov=np.pi/3)
    camera_pose = np.array([
    [1,0,0,0],
    [0,1,0,0],
    [0,0,1,3],
    [0,0,0,1]
    ])

    scene.add(camera, pose=camera_pose)

    # Light
    light = pyrender.DirectionalLight(color=np.ones(3), intensity=5.0)
    scene.add(light, pose=camera_pose)

    # Render
    r = pyrender.OffscreenRenderer(1024,1024)
    color, depth = r.render(scene)
    
    image = Image.fromarray(color)
    image.save(out_path)
    convert_img  = convert_white_bg_to_alpha(out_path, blur_size=0, brightness_factor=1.0)
    convert_img.save(out_path)
    
def convert_to_alpha_hsv(image_path,
                         lower_green=(35, 40, 40),
                         upper_green=(85, 255, 255),
                         blur_size=5):
    bgr = cv2.imread(image_path)
    if bgr is None:
        raise ValueError("Không đọc được ảnh")
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    mask = cv2.inRange(hsv, np.array(lower_green), np.array(upper_green))
    mask = cv2.bitwise_not(mask)
    if blur_size > 1:
        mask = cv2.GaussianBlur(mask, (blur_size, blur_size), 0)
    rgba = np.dstack((rgb, mask))
    return Image.fromarray(rgba)


def convert_white_bg_to_alpha(image_path,
                              sat_threshold=40,
                              val_threshold=200,
                              blur_size=5,
                              brightness_factor=1.5):
    # Dùng PIL thay vì cv2 để tránh BGR/RGB confusion
    pil_img = Image.open(image_path).convert("RGB")
    rgb = np.array(pil_img)                          # shape (H, W, 3), đúng RGB

    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    h, s, v = cv2.split(hsv)
    white_mask = (s < sat_threshold) & (v > val_threshold)
    mask = np.where(white_mask, 0, 255).astype(np.uint8)
    if blur_size > 1:
        mask = cv2.GaussianBlur(mask, (blur_size, blur_size), 0)
    rgba = np.dstack((rgb, mask)).astype(np.float32)
    rgba[..., :3] = np.clip(rgba[..., :3] * brightness_factor, 0, 255)
    rgba = rgba.astype(np.uint8)
    return Image.fromarray(rgba)





if __name__ == "__main__":
    
    render_glb(
        glb_path="/home/mq4060/data_aicloud/workspace/loc_p/Grounded-SAM-2/generated_images/3d/textured_construction_truck-(77).glb",
        out_path="rendered_construction_truck-(77).png",
        yaw_deg=130,
        pitch_deg=0,
        img_size=1024,
        convert_alpha=True,
        alpha_bg_color=(255, 255, 255),
        alpha_threshold=30,
        alpha_out_path="rendered_construction_truck-(77)_alpha.png",
    )