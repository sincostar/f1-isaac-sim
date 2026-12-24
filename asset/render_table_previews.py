"""Render the manual-crank desk height variants with Isaac Sim Replicator."""

from pathlib import Path

from isaacsim import SimulationApp


ROOT = Path(__file__).resolve().parent
TABLE = ROOT / "table"
VARIANTS = (
    (TABLE / "table.usd", TABLE / "previews" / "table_605mm.png", 0.605),
    (TABLE / "table_722mm.usd", TABLE / "previews" / "table_722mm.png", 0.722),
    (TABLE / "table_900mm.usd", TABLE / "previews" / "table_900mm.png", 0.900),
)


def main():
    app = SimulationApp({"headless": True, "renderer": "RayTracedLighting", "width": 1200, "height": 900})

    import omni.replicator.core as rep
    import omni.usd
    from PIL import Image, ImageEnhance

    for usd_path, image_path, height in VARIANTS:
        print(f"Rendering {usd_path.name} -> {image_path.name}", flush=True)
        image_path.parent.mkdir(parents=True, exist_ok=True)
        if not omni.usd.get_context().open_stage(str(usd_path)):
            raise RuntimeError(f"Could not open USD stage {usd_path}")
        for _ in range(12):
            app.update()

        # A neutral studio floor and broad lights make the frame and crank legible.
        rep.create.plane(scale=(5.0, 5.0, 1.0), position=(0, 0, -0.012))
        rep.create.light(light_type="Dome", intensity=1200, color=(1.0, 0.96, 0.91))
        rep.create.light(light_type="Distant", intensity=2500, rotation=(-35, -25, 0), color=(1.0, 1.0, 1.0))
        camera = rep.create.camera(
            position=(2.45, -2.65, 1.65),
            look_at=(0.0, 0.0, height * 0.48),
            focal_length=45.0,
        )
        render_product = rep.create.render_product(camera, (1200, 900))
        rgb = rep.AnnotatorRegistry.get_annotator("rgb")
        rgb.attach(render_product)
        rep.orchestrator.step(rt_subframes=12, delta_time=0.0)
        data = rgb.get_data()
        if data is None or not getattr(data, "size", 0):
            raise RuntimeError(f"Isaac Sim returned an empty render for {usd_path}")
        image = Image.fromarray(data).convert("RGB")
        image = ImageEnhance.Brightness(image).enhance(0.82)
        image = ImageEnhance.Contrast(image).enhance(1.08)
        image = ImageEnhance.Color(image).enhance(1.20)
        image.save(image_path, quality=95)
        rgb.detach()
        render_product.destroy()
        print(f"Saved {image_path} ({image_path.stat().st_size} bytes)", flush=True)

    app.close()


if __name__ == "__main__":
    main()
