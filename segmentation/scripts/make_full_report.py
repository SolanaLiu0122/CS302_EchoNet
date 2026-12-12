"""Full English report: threshold, Dice fine-tune, boundary loss, and reliability."""

import os

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.shared import Inches, Pt, RGBColor

ROOT = os.path.dirname(os.path.abspath(__file__))
BASE_FIG = os.path.join(ROOT, "output", "baseline", "compare")
FINE_FIG = os.path.join(ROOT, "output", "dice_finetune", "compare")
BOUND_FIG = os.path.join(ROOT, "output", "boundary_finetune", "compare")
OUT = os.path.join(os.path.dirname(ROOT), "EchoNet_LV_segmentation_report.docx")


def add_table(doc, headers, rows):
    table = doc.add_table(rows=1 + len(rows), cols=len(headers))
    table.style = "Table Grid"
    for index, header in enumerate(headers):
        cell = table.rows[0].cells[index]
        cell.text = header
        for paragraph in cell.paragraphs:
            for run in paragraph.runs:
                run.bold = True
                run.font.size = Pt(9)
    for r, row in enumerate(rows):
        for c, value in enumerate(row):
            cell = table.rows[r + 1].cells[c]
            cell.text = value
            for paragraph in cell.paragraphs:
                for run in paragraph.runs:
                    run.font.size = Pt(9)
    doc.add_paragraph()


def caption(doc, text):
    paragraph = doc.add_paragraph()
    run = paragraph.add_run(text)
    run.italic = True
    run.font.size = Pt(10)
    run.font.color.rgb = RGBColor(0x44, 0x44, 0x44)
    paragraph.paragraph_format.space_after = Pt(10)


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
    doc.add_picture(path, width=Inches(6.3))
    caption(doc, text)


def main():
    doc = Document()
    section = doc.sections[0]
    section.top_margin = Inches(0.75)
    section.bottom_margin = Inches(0.75)
    section.left_margin = Inches(0.85)
    section.right_margin = Inches(0.85)
    style = doc.styles["Normal"]
    style.font.name = "Calibri"
    style.font.size = Pt(11)

    title = doc.add_heading("Left-ventricle segmentation on EchoNet-Dynamic", level=0)
    title.alignment = WD_ALIGN_PARAGRAPH.LEFT
    subtitle = doc.add_paragraph(
        "Decision threshold, a short Dice fine-tune, a boundary-loss check, and test-set reliability"
    )
    subtitle.runs[0].italic = True
    subtitle.runs[0].font.size = Pt(12)

    heading(doc, "Motivation")
    body(
        doc,
        "The released EchoNet-Dynamic segmenter is already strong: on the test set, pooled Dice is 0.915704 "
        "when a pixel is called ventricle only if its logit is above 0. The useful question is not whether a new "
        "network can be trained from scratch. It is where the remaining error sits, and which small change can "
        "move it without letting the test set choose the setting.",
    )
    body(
        doc,
        "The 20 lowest-Dice validation videos point at the error. Fourteen are painted too small, four are shifted "
        "relative to the human contour, and two are in the wrong place. Speckles outside the cavity are not the "
        "main failure. A lower decision threshold is the direct response to “too small.” A Dice term in the loss "
        "is a short attempt to make the overlap itself part of training. A boundary term is a check on whether "
        "the contour, rather than the overlap count, is what still needs a push. Each idea is stopped if it does "
        "not move the masks.",
    )

    heading(doc, "Process")
    body(
        doc,
        "The network stayed the released DeepLabv3-ResNet50 checkpoint (39,633,729 parameters, one output channel). "
        "Nothing was retrained before the threshold study. The validation set was scored at logit thresholds "
        "−1, −0.5, 0, and 0.5. The highest pooled Dice selected the threshold. The test set was then scored only "
        "at 0 and at that chosen value.",
    )
    body(
        doc,
        "The fine-tune started from the same checkpoint. For five epochs the loss was mean pixel cross-entropy "
        "plus a soft Dice term, with SGD at learning rate 1e-5, momentum 0.9, batch size 20, and weight decay 0. "
        "The kept epoch was the one with the highest validation Dice at logit greater than 0. Its threshold was "
        "chosen again on the validation set, and the test set was again run only at 0 and at −0.5.",
    )
    body(
        doc,
        "The boundary run added a normalized signed-distance term to that same loss and trained one epoch at "
        "1e-5. Three validation frames were compared with the Dice-only model. They did not move, so this "
        "checkpoint was not scored on the test set. After those choices were fixed, the four test settings that "
        "had already been run were scored again with per-video Dice, a failure count, and contour distance. "
        "Those new numbers were not used to pick a threshold.",
    )

    heading(doc, "Data and measurements")
    body(
        doc,
        "EchoNet-Dynamic contains 10,030 apical four-chamber videos. Segmentation uses two frames from each video: "
        "end-diastole (ED, the larger traced cavity) and end-systole (ES, the smaller one). Frames are 112 by 112. "
        "The split file lists 7,465 training, 1,288 validation, and 1,277 test videos. Training loaded 7,460 videos. "
        "Evaluation keeps videos that have both traces: all 1,288 validation videos, and 1,276 test videos "
        "(2,552 frames). Pixel normalization used the mean and standard deviation of 128 training videos drawn "
        "with seed 0, and the same values were reused in every later run.",
    )
    body(
        doc,
        "A pixel is inside the ventricle when its logit is above the threshold. Logit greater than 0 is the "
        "official rule and matches a probability above 0.5. The training loss does not use the threshold. "
        "Pooled Dice sums overlap across frames and then forms one ratio, so a large cavity weighs more than a "
        "small one. The reliability pass also gives every video one vote: Dice is computed from that video’s two "
        "frames, then averaged. A video is counted as a failure when that two-frame Dice is below 0.5. HD95 is "
        "the 95th percentile of the distance between the predicted contour and the human contour, averaged over "
        "frames and reported in pixels. In every figure, blue is the prediction and green is the human contour. "
        "The figures are validation examples chosen to show error types. They are not the test score.",
    )

    heading(doc, "Threshold")
    body(
        doc,
        "On the same 1,288 validation videos, pooled Dice was 0.914167 at 0, 0.916508 at −0.5, 0.913274 at −1, "
        "and 0.906053 at 0.5. Logit greater than −0.5 was highest overall and also highest on ED and on ES, so "
        "it was selected. Validation loss stayed 0.038286 at every threshold.",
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
        "Test Dice rises by 0.0022. The gain is larger at end-systole (+0.0030) than at end-diastole (+0.0011), "
        "which matches the frames that were most often under-filled. Test loss is 0.038024 at both rows. "
        "The four figures below hold the official weights fixed. The left panel is threshold 0 and the right panel is −0.5.",
    )
    figure(
        doc,
        os.path.join(BASE_FIG, "02_ES_Too_small.png"),
        "Figure 1. Too small, end-systole, validation video 0X374099556945A9EA. Dice 0.422 to 0.508. The blue region grows toward the missed part of the cavity.",
    )
    figure(
        doc,
        os.path.join(BASE_FIG, "05_ED-ES_Too_small.png"),
        "Figure 2. Too small on both frames, 0X4563D5F18EF850. ED 0.774 to 0.811. ES 0.712 to 0.751.",
    )
    figure(
        doc,
        os.path.join(BASE_FIG, "09_ED_Too_small.png"),
        "Figure 3. Already near the contour, 0X20586B1BD35F38C9, end-diastole. Dice falls from 0.645 to 0.598 because −0.5 spills past the right edge.",
    )
    figure(
        doc,
        os.path.join(BASE_FIG, "01_ED-ES_Wrong_place.png"),
        "Figure 4. Wrong place, 0X52832AF3B2EE7826. ED 0.255 to 0.309. ES 0.280 to 0.459. The score rises because the wrong region grows. The traced cavity stays empty.",
    )

    heading(doc, "Dice fine-tune")
    body(
        doc,
        "Five epochs were run. Validation Dice at logit greater than 0 was 0.914978, 0.915108, 0.914673, "
        "0.914510, and 0.915036. Epoch 1 was kept. A new validation sweep on that checkpoint gave 0.915108 at 0, "
        "0.916734 at −0.5, 0.913173 at −1, and 0.907761 at 0.5. The same rule again selected −0.5. "
        "End-diastole alone was slightly higher at 0 (0.901857 versus 0.901343).",
    )
    add_table(
        doc,
        ["Test, fine-tuned weights", "Dice overall", "Dice ED", "Dice ES", "IoU overall"],
        [
            ["0", "0.916491", "0.903884", "0.924390", "0.845854"],
            ["−0.5", "0.918176", "0.903764", "0.927270", "0.848730"],
            ["Change inside this model", "+0.001685", "−0.000120", "+0.002880", "+0.002876"],
            ["Minus official weights at −0.5", "+0.000265", "−0.000251", "+0.000632", "+0.000453"],
        ],
    )
    body(
        doc,
        "At the shared operating point, test Dice moves from 0.917911 to 0.918176. The extra 0.0003 comes from "
        "end-systole. End-diastole is slightly worse. The figures hold the threshold at −0.5, so the difference "
        "is the weight update. Left is the official checkpoint. Right is epoch 1.",
    )
    figure(
        doc,
        os.path.join(FINE_FIG, "02_ES_Too_small.png"),
        "Figure 5. Clearest fine-tune gain, same end-systole frame as Figure 1. Dice 0.508 to 0.596. More of the right side is filled. The lower tip is still missed.",
    )
    figure(
        doc,
        os.path.join(FINE_FIG, "05_ED-ES_Too_small.png"),
        "Figure 6. End-diastole 0.811 to 0.827. End-systole 0.751 to 0.753 and still misses the lower part.",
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

    heading(doc, "Boundary loss")
    body(
        doc,
        "One further epoch added a signed-distance term. Inside the human mask the target distance is negative "
        "and outside it is positive, and each frame is scaled by its own maximum absolute distance. The term was "
        "added to cross-entropy and soft Dice. At learning rate 1e-5, validation Dice at logit greater than 0 "
        "stayed 0.914978, the same value as the Dice-only run before any weight update. The boundary term itself "
        "was about −0.008, against a Dice term of about 0.123. The three comparison frames, again at logit "
        "greater than −0.5, changed by about 0.001 to 0.003. The test set was not run.",
    )
    figure(
        doc,
        os.path.join(BOUND_FIG, "02_ES_Too_small.png"),
        "Figure 9. Boundary check, end-systole. Dice fine-tune 0.596, boundary epoch 0.595. The lower tip is still missed.",
    )
    figure(
        doc,
        os.path.join(BOUND_FIG, "09_ED_Too_small.png"),
        "Figure 10. Boundary check, end-diastole. Dice 0.588 to 0.590. The spill past the right edge remains.",
    )
    figure(
        doc,
        os.path.join(BOUND_FIG, "01_ED-ES_Wrong_place.png"),
        "Figure 11. Boundary check, wrong place. ED 0.442 to 0.440. ES 0.550 to 0.547. The prediction stays outside the green contour.",
    )

    heading(doc, "Reliability on the test set")
    body(
        doc,
        "The four settings above were scored once more on the same 1,276 test videos. Pooled Dice matches the "
        "earlier test tables at every row, so the new script did not change the old metric. Mean per-video Dice "
        "is a little lower than pooled Dice because small cavities count equally. No video has a two-frame Dice "
        "below 0.5. Mean contour distance stays near 3.2 pixels on a 112 by 112 image.",
    )
    add_table(
        doc,
        ["Setting", "Threshold", "Dice pooled", "Dice per video", "Videos below 0.5", "HD95 (pixels)"],
        [
            ["Official", "0", "0.915704", "0.911980", "0", "3.2472"],
            ["Official", "−0.5", "0.917911", "0.914548", "0", "3.2261"],
            ["Dice fine-tune, epoch 1", "0", "0.916491", "0.912800", "0", "3.2323"],
            ["Dice fine-tune, epoch 1", "−0.5", "0.918176", "0.914783", "0", "3.2170"],
        ],
    )
    body(
        doc,
        "Relative to the official model at threshold 0, the threshold change raises mean per-video Dice by "
        "0.002568 and brings the contour 0.021 pixels closer. At the same threshold −0.5, the fine-tune adds "
        "0.000235 to the per-video mean and 0.009 pixels of contour distance. The failure count does not "
        "separate the four rows.",
    )

    heading(doc, "Conclusions")
    body(
        doc,
        "The released model, used as published, scores 0.915704 pooled Dice on the test set. Choosing logit "
        "greater than −0.5 on the validation set raises the test score to 0.917911. That is the change that "
        "repeats: it fills cavities that were too small, especially at end-systole, and the same direction "
        "appears in pooled Dice, in the per-video mean, and in the pictures of under-filled frames.",
    )
    body(
        doc,
        "Five epochs of cross-entropy plus Dice keep epoch 1, and at the same threshold −0.5 the test score "
        "becomes 0.918176. The additional gain is about 0.0003, about one tenth of the threshold change, and "
        "end-diastole can move slightly the wrong way. One epoch of boundary loss at 1e-5 does not move the "
        "three checked contours. Across all four reported test settings, no video falls below a two-frame Dice "
        "of 0.5, and the average contour stays about 3.2 pixels from the human contour.",
    )

    heading(doc, "What improved")
    body(
        doc,
        "The operating point is now chosen on the validation set and checked on the test set, instead of being "
        "left at the official threshold of 0. The test gain from that choice is +0.002207 pooled Dice and "
        "+0.002568 mean per-video Dice, with a larger share at end-systole. The short fine-tune is a real but "
        "smaller step in the same direction: +0.000265 pooled Dice against the official model at −0.5. "
        "Figure 5 is the visible version of that step. The reliability table shows that this ordering is not an "
        "artifact of giving large cavities more weight.",
    )

    heading(doc, "Limitations")
    body(
        doc,
        "Both gains are small on a model that already scores about 0.92. A lower threshold spills when the mask "
        "already meets the contour, as in Figure 3, and that frame’s Dice falls. Neither the threshold nor the "
        "fine-tune repairs a mask in the wrong chamber. In Figures 4 and 8 the Dice rises because the wrong "
        "region grows. The boundary experiment covers one epoch at 1e-5 only; it shows that this setting does "
        "not move the masks, and it does not exhaust boundary loss. The fine-tune also stopped improving after "
        "epoch 1, so more epochs at 1e-5 are unlikely to close the remaining gap.",
    )
    body(
        doc,
        "Pooled Dice hides a rare bad video. The new failure count answers a different question, and it is still "
        "coarse: one bad frame can be saved by a good frame from the same video, and a mean HD95 of 3.2 pixels "
        "does not show the worst contours. The eleven figures are validation examples, not a sample of the test "
        "set. No other threshold was scored on the test set, and the boundary checkpoint was not scored there.",
    )

    doc.save(OUT)
    print(OUT)


if __name__ == "__main__":
    main()
