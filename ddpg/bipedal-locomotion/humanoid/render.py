"""Render the simulated robot in software from MuJoCo geometry and export foot traces."""

import argparse
import csv
from pathlib import Path

import imageio.v2 as imageio
import mujoco
import numpy as np
import torch
from PIL import Image, ImageDraw

from .controller import MODELS, load_actor, make, policy_step, prior

SIZE = (864, 512)
VIEW = np.array([[0.94, 0.342, 0], [-0.093, 0.254, -0.963], [-0.329, 0.905, 0.271]])


def draw_robot(model, data, at, count, distance, ground, names):
    img = Image.new("RGB", SIZE, "#f7f5ef")
    draw = ImageDraw.Draw(img)
    camera = np.array([data.qpos[0] + 0.15, data.qpos[1], 1.0])

    def project(point):
        u, v, depth = VIEW @ (point - camera)
        return 432 + 168 * u, 260 + 168 * v, depth

    def line(a, b, color, width=1):
        draw.line((*project(a)[:2], *project(b)[:2]), fill=color, width=width)

    for x in range(int(camera[0]) - 8, int(camera[0]) + 9):
        line(
            np.array([x, camera[1] - 9, 0]), np.array([x, camera[1] + 9, 0]), "#deded7"
        )
    for y in range(int(camera[1]) - 8, int(camera[1]) + 9):
        line(
            np.array([camera[0] - 10, y, 0]),
            np.array([camera[0] + 10, y, 0]),
            "#deded7",
        )
    geoms = range(1, model.ngeom)
    for i in sorted(geoms, key=lambda g: project(data.geom_xpos[g])[2]):
        center = data.geom_xpos[i]
        radius = max(int(168 * model.geom_size[i, 0]), 2)
        side = names[i].split("_", 1)[0]
        color = {"left": "#087c75", "right": "#b75037"}.get(side, "#334d54")
        if model.geom_type[i] == mujoco.mjtGeom.mjGEOM_CAPSULE:
            axis = data.geom_xmat[i].reshape(3, 3)[:, 2]
            half = model.geom_size[i, 1] * axis
            poles = [center - half, center + half]
            line(*poles, color, 2 * radius)
        else:
            poles = [center]
        for pole in poles:
            x, y, _ = project(pole)
            draw.ellipse((x - radius, y - radius, x + radius, y + radius), fill=color)
    draw.rectangle((0, 0, SIZE[0], 52), fill="#18373d")
    draw.text(
        (22, 16),
        f"{at:05.2f} s    {distance:05.2f} m    {count} alternating landings",
        fill="white",
        font_size=20,
    )
    draw.text((22, 470), "LEFT FOOT", fill="#087c75", font_size=16)
    draw.text((136, 470), "RIGHT FOOT", fill="#b75037", font_size=16)
    draw.text((280, 470), f"Ground contact: {ground}", fill="#334d54", font_size=16)
    return np.asarray(img)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("model", choices=("baseline", *MODELS))
    p.add_argument("out", type=Path)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--steps", type=int, default=1000)
    args = p.parse_args()
    if args.steps < 1:
        p.error("Provide a positive step count")
    torch.set_num_threads(1)
    actor = load_actor(args.model)
    base = prior()
    env = make(args.steps)
    raw = env.unwrapped
    feet = [raw.model.geom(n).id for n in ("left_foot", "right_foot")]
    floor = raw.model.geom("floor").id
    names = [
        (raw.model.geom(i).name or raw.model.body(raw.model.geom_bodyid[i]).name or "")
        for i in range(raw.model.ngeom)
    ]
    obs, _ = env.reset(seed=args.seed)
    distance = 0.0
    args.out.mkdir(exist_ok=False, parents=True)
    with (
        imageio.get_writer(args.out / "rollout.mp4", fps=1 / 0.03, quality=8) as movie,
        (args.out / "foot_contacts.csv").open("w", newline="") as file,
    ):
        writer = csv.writer(file)
        writer.writerow(
            [
                "time_s",
                "left_force_N",
                "right_force_N",
                "left_clearance_m",
                "right_clearance_m",
                "left_x_m",
                "right_x_m",
                "switches",
                "forward_m",
            ]
        )
        for step in range(1, args.steps + 1):
            obs, _, fell, timeout, info = env.step(policy_step(actor, base, env, obs))
            distance += info["x_velocity"] * raw.dt
            data = raw.data
            loads = [0.0, 0.0]
            local = np.zeros(6)
            contact_sides = set()
            for i, contact in enumerate(data.contact):
                for side, foot in enumerate(feet):
                    if {contact.geom1, contact.geom2} == {floor, foot}:
                        contact_sides.add(side)
                        mujoco.mj_contactForce(raw.model, data, i, local)
                        f = contact.frame.reshape(3, 3)[:, 2] @ local[:3]
                        loads[side] += f if contact.geom2 == foot else -f
            gaps = data.geom_xpos[feet, 2] - raw.model.geom_size[feet, 0]
            count = info["alternating_landings"]
            writer.writerow(
                [
                    step * raw.dt,
                    *loads,
                    *gaps,
                    *data.geom_xpos[feet, 0],
                    count,
                    distance,
                ]
            )
            if step % 2 == 0 or fell or timeout:
                ground = {
                    (): "neither foot",
                    (0,): "left",
                    (1,): "right",
                    (0, 1): "both feet",
                }
                movie.append_data(
                    draw_robot(
                        raw.model,
                        data,
                        step * raw.dt,
                        count,
                        distance,
                        ground[tuple(sorted(contact_sides))],
                        names,
                    )
                )
            if fell or timeout:
                break
    env.close()
    print("Final step, distance, transfers:", step, distance, count)


if __name__ == "__main__":
    main()
