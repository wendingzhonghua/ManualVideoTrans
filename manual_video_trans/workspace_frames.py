def route_frame_to_workspace(
    workspace: str,
    image,
    position: float,
    manual_source_canvas,
    manual_preview_canvas,
    removal_page,
    subtitle_page,
    removal_scan_active: bool = False,
) -> None:
    if workspace == "manual":
        manual_source_canvas.set_frame(image)
        manual_preview_canvas.set_frame(image)
    elif workspace == "removal":
        if not removal_scan_active:
            removal_page.set_frame(image, position)
    elif workspace == "merge":
        subtitle_page.set_frame(image, position)
