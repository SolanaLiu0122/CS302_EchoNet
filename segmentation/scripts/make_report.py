"""Short English report: threshold study and Dice fine-tune."""

import os

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.shared import Inches, Pt, RGBColor

ROOT = os.path.dirname(os.path.abspath(__file__))
BASE_FIG = os.path.join(ROOT, "output", "baseline", "compare")
FINE_FIG = os.path.join(ROOT, "output", "dice_finetune", "compare")
OUT = os.path.join(os.path.dirname(ROOT), "EchoNet_segmentation_report.docx")


def add_table(doc, headers, rows):
    table = doc.add_table(rows=1 + len(rows), cols=len(headers))
    table.style = "Table Grid"
    for index, header in enumerate(headers):
        cell = table.rows[0].cells[index]
        cell.text = header
        for paragraph in cell.paragraphs:
            for run in paragraph.runs:
                run.bold = True
                run.font.size = Pt(10)
    for r, row in enumerate(rows):
        for c, value in enumerate(row):
            cell = table.rows[r + 1].cells[c]
            cell.text = value
            for paragraph in cell.paragraphs:
                for run in paragraph.runs:
                    run.font.size = Pt(10)
    doc.add_paragraph()


def caption(doc, text):
    paragraph = doc.add_paragraph()
    run = paragraph.add_run(text)
    run.italic = True
    run.font.size = Pt(10)
    run.font.color.rgb = RGBColor(0x44, 0x44, 0x44)
    paragraph.paragraph_format.space_after = Pt(12)


def body(doc, text):
    paragraph = doc.add_paragraph(text)
    paragraph.paragraph_format.space_after = Pt(8)
    for run in paragraph.runs:
        run.font.size = Pt(11)


def heading(doc, text):
    paragraph = doc.add_heading(text, level=1)
    for run in paragraph.runs:
        run.font.color.rgb = RGBColor(0x1F, 0x3A, 0x5F)


def figure(doc, path, text):
    doc.add_picture(path, width=Inches(6.4))
    caption(doc, text)


def main():
    doc = Document()
    section = doc.sections[0]
    section.top_margin = Inches(0.8)
    section.bottom_margin = Inches(0.8)
    section.left_margin = Inches(0.85)
    section.right_margin = Inches(0.85)
    style = doc.styles["Normal"]
    style.font.name = "Calibri"
    style.font.size = Pt(11)

    title = doc.add_heading("Left-ventricle segmentation on EchoNet-Dynamic", level=0)
    title.alignment = WD_ALIGN_PARAGRAPH.LEFT
    subtitle = doc.add_paragraph("Threshold choice and a short Dice fine-tune")
    subtitle.runs[0].italic = True
    subtitle.runs[0].font.size = Pt(12)

    body(
        doc,
        "This note reports two changes to the official EchoNet-Dynamic segmentation model. "
        "The network stayed DeepLabv3-ResNet50. The first change is the decision threshold. "
        "The second is a five-epoch fine-tune that adds a Dice term to the loss. "
        "The threshold, and the epoch that was kept, were chosen on the validation set only. "
        "The test set was scored afterward, and only at the thresholds that had already been chosen.",
    )

    heading(doc, "What was measured")
    body(
        doc,
        "Each video contributes two frames: end-diastole (ED, the largest cavity) and end-systole "
        "(ES, the smallest). Frames are 112 by 112. The released checkpoint has 39,633,729 parameters. "
        "A pixel is inside the ventricle when its logit is above a threshold. The official threshold is 0, "
        "which is the same rule as a probability above 0.5. Dice and IoU are pooled: overlap and area are "
        "summed across frames, then turned into one ratio, so a larger cavity counts more than a small one. "
        "The validation split has 1,288 videos. The test split has 1,276 videos and 2,552 frames. "
        "The loss does not use the threshold, which is why a threshold change leaves the loss unchanged.",
    )
    body(
        doc,
        "On the 20 lowest-Dice validation videos, 14 are too small, 4 are shifted, and 2 are in the wrong place. "
        "The usual failure is a cavity painted inside the human contour but not filled, often missing the far end of the cavity. "
        "Isolated blue speckles outside the contour are not the main error.",
    )

    heading(doc, "Result 1: a lower decision threshold")
    body(
        doc,
        "Four thresholds were scored on the same 1,288 validation videos. Logit greater than −0.5 had the highest "
        "pooled Dice, and it was also highest on ED and on ES. Validation Dice was 0.914167 at 0, 0.916508 at −0.5, "
        "0.913274 at −1, and 0.906053 at 0.5. The test set was then run only at 0 and at −0.5.",
    )
    add_table(
        doc,
        ["Test threshold", "Dice overall", "Dice ED", "Dice ES", "IoU overall"],
        [
            ["0 (official rule)", "0.915704", "0.902950", "0.923655", "0.844514"],
            ["−0.5 (chosen on val)", "0.917911", "0.904015", "0.926638", "0.848277"],
            ["Change", "+0.002207", "+0.001065", "+0.002983", "+0.003763"],
        ],
    )
    body(
        doc,
        "Overall test Dice rises by 0.0022. The gain is larger at end-systole than at end-diastole. "
        "The same direction had already appeared on the validation set, where overall Dice rose by 0.0023. "
        "This is the larger of the two changes in the study. In the figures, blue is the prediction and green is the human contour. "
        "The left panel is threshold 0 and the right panel is −0.5. These four frames were picked from the validation set "
        "before the test run. They show the kinds of error. They are not the test score.",
    )
    figure(
        doc,
        os.path.join(BASE_FIG, "02_ES_Too_small.png"),
        "Figure 1. Too small, end-systole. Dice 0.422 to 0.508. The blue region grows toward the part of the cavity that was missed.",
    )
    figure(
        doc,
        os.path.join(BASE_FIG, "05_ED-ES_Too_small.png"),
        "Figure 2. Too small on both frames. ED 0.774 to 0.811. ES 0.712 to 0.751.",
    )
    figure(
        doc,
        os.path.join(BASE_FIG, "09_ED_Too_small.png"),
        "Figure 3. Too small, but already near the contour. ED Dice falls from 0.645 to 0.598 because −0.5 spills past the right edge.",
    )
    figure(
        doc,
        os.path.join(BASE_FIG, "01_ED-ES_Wrong_place.png"),
        "Figure 4. Wrong place. ED 0.255 to 0.309. ES 0.280 to 0.459. The score rises because the wrong region grows. The traced cavity stays empty.",
    )

    heading(doc, "Result 2: five epochs with a Dice term")
    body(
        doc,
        "The same network was then trained for five epochs from the released weights. The loss was the average pixel "
        "cross-entropy plus a soft Dice term, with learning rate 1e-5. The checkpoint that was kept is epoch 1, "
        "the epoch with the highest validation Dice at logit greater than 0 (0.915108, against 0.914167 before fine-tuning). "
        "Epochs 2, 3, and 4 scored 0.914673, 0.914510, and 0.915036, so further epochs at this learning rate did not help. "
        "The threshold was chosen again on the validation set. Overall Dice was 0.915108 at 0, 0.916734 at −0.5, "
        "0.913173 at −1, and 0.907761 at 0.5. The rule again selected −0.5. End-diastole alone was slightly higher at 0 "
        "(0.901857 versus 0.901343), but the pre-set rule uses the overall score.",
    )
    add_table(
        doc,
        ["Test, fine-tuned weights", "Dice overall", "Dice ED", "Dice ES", "IoU overall"],
        [
            ["0", "0.916491", "0.903884", "0.924390", "0.845854"],
            ["−0.5", "0.918176", "0.903764", "0.927270", "0.848730"],
            ["Change inside this model", "+0.001685", "−0.000120", "+0.002880", "+0.002876"],
            ["Minus official weights, same −0.5", "+0.000265", "−0.000251", "+0.000632", "+0.000453"],
        ],
    )
    body(
        doc,
        "At the shared operating point, logit greater than −0.5, test Dice moves from 0.917911 to 0.918176. "
        "The extra 0.0003 comes from end-systole. End-diastole is slightly worse. "
        "The figures below hold the threshold fixed at −0.5, so the difference is the fine-tune. "
        "Left is the official checkpoint. Right is epoch 1.",
    )
    figure(
        doc,
        os.path.join(FINE_FIG, "02_ES_Too_small.png"),
        "Figure 5. The clearest fine-tune gain. End-systole Dice 0.508 to 0.596. More of the right side of the cavity is filled. The lower tip is still missed.",
    )
    figure(
        doc,
        os.path.join(FINE_FIG, "05_ED-ES_Too_small.png"),
        "Figure 6. A small fill at end-diastole (0.811 to 0.827). End-systole is almost unchanged (0.751 to 0.753) and still misses the lower part.",
    )
    figure(
        doc,
        os.path.join(FINE_FIG, "09_ED_Too_small.png"),
        "Figure 7. Almost the same mask. Dice falls from 0.598 to 0.588. The blue region bulges a little farther past the right edge.",
    )
    figure(
        doc,
        os.path.join(FINE_FIG, "01_ED-ES_Wrong_place.png"),
        "Figure 8. Wrong place after fine-tuning. ED 0.309 to 0.442. ES 0.459 to 0.550. The main blue region is still outside the green contour.",
    )

    heading(doc, "What the numbers mean")
    body(
        doc,
        "The released model is already accurate: pooled test Dice is 0.916 before any change made here. "
        "On that base, the decision rule is the change that moves the test number. Lowering the threshold from 0 to −0.5 "
        "raises test Dice by 0.0022, and it does so by filling cavities that were too small, especially at end-systole. "
        "That matches the dominant error in the worst validation cases. The five-epoch fine-tune points the same way, "
        "but once the threshold is already −0.5 the additional test gain is about 0.0003. "
        "Both numbers were obtained without letting the test set choose the threshold or the epoch.",
    )

    heading(doc, "Limitations")
    body(
        doc,
        "A gain of 0.002, and a further 0.0003, is small on a model that already scores about 0.92. "
        "A lower threshold is not free: frames that already meet the contour can spill, as in Figure 3, and that frame’s Dice falls. "
        "Neither change repairs a mask that sits in the wrong chamber. In Figures 4 and 8 the Dice rises because the wrong region grows, "
        "not because the traced cavity is filled. The fine-tune also stopped improving after epoch 1, so more epochs at 1e-5 are unlikely "
        "to move that case. Pooled Dice gives extra weight to large cavities, so a rare failure changes the headline number very little "
        "even when the contour on that video is badly wrong. The eight figures are validation examples chosen to show error types. "
        "They are not a draw from the test set, and they should not be read as the test result.",
    )

    doc.save(OUT)
    print(OUT)


if __name__ == "__main__":
    main()
