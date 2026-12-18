from manual_video_trans.subtitle import SubtitleCue, SubtitleDocument


def test_generated_ass_disables_outline_and_shadow():
    document = SubtitleDocument(
        cues=[SubtitleCue(start=0, end=1, text="示例字幕")]
    )

    generated = document.to_ass(1920, 1080)

    style = next(line for line in generated.splitlines() if line.startswith("Style:"))
    dialogue = next(
        line for line in generated.splitlines() if line.startswith("Dialogue:")
    )
    assert ",1,0,0,5," in style
    assert r"\bord0\shad0" in dialogue
