from __future__ import annotations

from pathlib import Path
import json

import pandas as pd


HERE = Path(__file__).resolve().parent
SOURCE = HERE / "vader_preliminary_outputs" / "hidden_dissatisfaction_sample_200.csv"
OUTPUT = HERE / "vader_preliminary_outputs" / "hidden_dissatisfaction_manual_annotation_200.csv"
SUMMARY_OUTPUT = HERE / "vader_preliminary_outputs" / "manual_annotation_summary.json"
POSITIVE_OUTPUT = HERE / "vader_preliminary_outputs" / "validated_hidden_dissatisfaction_45.csv"


# First annotation batch, reviewed against the saved rubric on 2026-08-03.
# Indexes are one-based positions in the fixed-seed 200-row source sample.
LABELS = {
    1: (0, "Past wrinkle concern is improved by the current product.", []),
    2: (0, "Entirely positive evaluation; no current-product complaint.", []),
    3: (0, "Eye irritation is explicitly negated.", []),
    4: (0, "Dryness and problems with other lotions are resolved by this product.", []),
    5: (0, "Negative words describe dirt removed by the product.", []),
    6: (1, "Current product smells bad despite working well.", ["sensory"]),
    7: (0, "Negative language describes the user's prior condition.", []),
    8: (0, "Criticises another mask type and praises the current product.", []),
    9: (1, "Current product is evaluated as average and not good.", ["functional"]),
    10: (0, "Dryness refers to other acne treatments; current product is praised.", []),
    11: (0, "Chapped lips are a prior problem healed by the product.", []),
    12: (0, "Dry and sensitive skin is a prior condition; product is praised.", []),
    13: (0, "Prior skin problems and other products are contrasted with a positive result.", []),
    14: (0, "Mentions other reviewers and possible faulty units but reports no own complaint.", []),
    15: (0, "Pain refers to other charcoal strips; current strips are praised.", []),
    16: (0, "Entirely positive current-product evaluation.", []),
    17: (1, "Reports some breakouts while using the current product.", ["reactivity"]),
    18: (1, "Current product offers average performance for a higher price.", ["value"]),
    19: (0, "Rhetorical desire to dislike the format is followed by clear praise.", []),
    20: (0, "Packaging criticism is attributed to other people, not the reviewer.", []),
    21: (0, "Entirely positive value and performance evaluation.", []),
    22: (0, "Painful acne is a prior condition improved by the product.", []),
    23: (0, "No complaint; oily residue is explicitly negated.", []),
    24: (0, "Dead skin and dirt describe what the product removes.", []),
    25: (0, "Rejects other reviewers' taste complaints and says the product tastes fine.", []),
    26: (0, "Breakouts are explicitly negated.", []),
    27: (0, "Painful acne and allergy are prior conditions improved by the product.", []),
    28: (0, "Overhyping refers to a general concern; current product is strongly praised.", []),
    29: (1, "Current product is sticky and caused sensitive-skin flare-up.", ["reactivity", "sensory"]),
    30: (1, "Current packaging makes the remaining product hard to access.", ["packaging"]),
    31: (1, "No noticeable result and uncertainty about effectiveness.", ["functional"]),
    32: (1, "No reduction in lines and current product dries the under-eye area.", ["reactivity", "functional"]),
    33: (0, "Damage occurred after the reviewer dropped the tool.", []),
    34: (1, "Roller ball repeatedly gets stuck during normal use.", ["packaging"]),
    35: (1, "Current product is judged too expensive at full price.", ["value"]),
    36: (1, "Current product shows limited results and pills under makeup.", ["functional"]),
    37: (0, "Complaint is explicitly about broken packaging, excluded by the rubric.", []),
    38: (0, "Entirely positive current-product evaluation.", []),
    39: (0, "No complaint; residue concern is explicitly negated.", []),
    40: (0, "Dark circles are described as improved by the product.", []),
    41: (0, "Acne is a prior condition and the current product is improving it.", []),
    42: (0, "Messiness refers to other cotton products; current product is recommended.", []),
    43: (0, "Other reviews and prior insecurity are contrasted with a positive result.", []),
    44: (0, "Tiredness and stress are conditions relieved by the product.", []),
    45: (1, "Current product is evaluated as nothing special.", ["functional"]),
    46: (1, "Current product caused blotches and long-lasting nail stains.", ["functional"]),
    47: (0, "Dryness is a prior condition immediately relieved by the product.", []),
    48: (0, "Dry lips are a prior condition improved by the product.", []),
    49: (0, "Dead skin is removed by the product; evaluation is positive.", []),
    50: (0, "Harshness is negated and the current product is praised.", []),
}

LABELS.update({
    51: (0, "Irritation and razor burn are conditions the product prevents or treats.", []),
    52: (0, "Past acne breakouts were reduced by the current product.", []),
    53: (0, "Cystic acne is a prior condition effectively treated by the product.", []),
    54: (0, "Fine lines are described as improved by the product.", []),
    55: (1, "Current product is considered incredibly expensive despite strong results.", ["value"]),
    56: (0, "No complaint; makeup discomfort is explicitly negated.", []),
    57: (0, "Harshness and dryness concern other cleansers and are negated for this one.", []),
    58: (0, "Comparison criticises another package; current product is judged hydrating and usable.", []),
    59: (0, "Entirely positive current-product evaluation.", []),
    60: (0, "Breakouts and blackheads are prior problems improved by the product.", []),
    61: (1, "Current tanning product caused prolonged spotty staining when a hand area was missed.", ["functional"]),
    62: (1, "Pump is difficult to operate and no skin improvement is noticeable.", ["packaging", "functional"]),
    63: (0, "Skin reaction is explicitly negated.", []),
    64: (0, "Entirely positive current-product evaluation.", []),
    65: (1, "Daily use dries the skin and the product is difficult to spread.", ["reactivity", "sensory"]),
    66: (1, "Results remain incomplete and the smell or appearance is unpleasant before application.", ["functional", "sensory"]),
    67: (0, "Entirely positive current-product evaluation.", []),
    68: (1, "Current product has a weird smell, even though it is mild.", ["sensory"]),
    69: (0, "Breakouts, oil and redness are prior conditions improved by the product.", []),
    70: (0, "Clogging and irritation are explicitly negated.", []),
    71: (0, "Acne is a prior condition made manageable by the product.", []),
    72: (0, "Dead skin is removed by the product and the evaluation is positive.", []),
    73: (1, "Current product is considered too expensive to repurchase without a sale.", ["value"]),
    74: (0, "Price is acknowledged but the product is judged useful and efficient.", []),
    75: (1, "Current product is evaluated as an unremarkable everyday gloss.", ["functional"]),
    76: (0, "Entirely positive current-product evaluation.", []),
    77: (0, "Prior texture and dryness are improved by the product.", []),
    78: (0, "Dead skin, dirt and acne are described as improved by the product.", []),
    79: (1, "Current product leaves an odd smell on the reviewer.", ["sensory"]),
    80: (0, "Initial concern is resolved and the current product is praised.", []),
    81: (0, "Expected sensitivity reaction is explicitly reported as not occurring.", []),
    82: (0, "Dark circles are a prior problem improved by the product.", []),
    83: (0, "Breakouts and redness are prior problems improved by the product.", []),
    84: (1, "Current product is considered unacceptably expensive despite being effective.", ["value"]),
    85: (1, "Current product can be harsh on sensitive skin and risky near the eyes.", ["reactivity"]),
    86: (1, "Results are underwhelming and the current product smells weird.", ["functional", "sensory"]),
    87: (1, "Current product is described as pricey despite lasting a long time.", ["value"]),
    88: (1, "Current product has a weird self-tanner smell.", ["sensory"]),
    89: (0, "Acne and blackheads are prior conditions improved by the product.", []),
    90: (0, "Negative change concerns a replacement product; the reviewed product is praised.", []),
    91: (1, "Current product is difficult to spread over the skin.", ["sensory"]),
    92: (0, "Acne and texture are prior conditions improved by the product.", []),
    93: (1, "Current product does not provide enough winter moisture.", ["functional"]),
    94: (0, "Smaller facial change is explained by clear skin; no actual complaint is stated.", []),
    95: (1, "Current product has a very high price point.", ["value"]),
    96: (1, "Current product can leave visible white residue and requires careful application.", ["sensory"]),
    97: (1, "Current product is too shiny for daytime and only slightly improves wrinkles.", ["sensory", "functional"]),
    98: (1, "Current product caused eye tearing and burning.", ["reactivity"]),
    99: (1, "Current formula is less effective and insufficiently moisturizing in winter.", ["functional"]),
    100: (1, "Current product leaves the face feeling sticky.", ["sensory"]),
})

LABELS.update({
    101: (0, "Tired appearance and eye bags are prior conditions improved by the product.", []),
    102: (1, "Current product's price limits access despite strong results.", ["value"]),
    103: (0, "Past acne scarring and ineffective prior products are contrasted with improvement.", []),
    104: (0, "Dead skin and dullness are described as removed by the product.", []),
    105: (0, "Stubborn acne is a prior problem successfully treated by the product.", []),
    106: (0, "Cramps are described as helped by the product.", []),
    107: (1, "Current product is acknowledged as expensive, even though it is worthwhile.", ["value"]),
    108: (0, "Oil and breakouts are prior concerns improved by the product.", []),
    109: (0, "Entirely positive current-product evaluation.", []),
    110: (1, "Current product's price is considered high.", ["value"]),
    111: (0, "Acne scars are described as improved by the product.", []),
    112: (1, "Reviewer wishes the current product were unscented.", ["sensory"]),
    113: (1, "Sticky texture restricts use to nighttime and the included scoop is wasteful.", ["sensory", "packaging"]),
    114: (0, "Tackiness is framed as a general preference condition, not the reviewer's complaint.", []),
    115: (0, "Breakout concerns another product; the reviewed product is praised.", []),
    116: (1, "Current product is too strong for use on the reviewer's face.", ["reactivity"]),
    117: (0, "Acne is a condition controlled by the current product.", []),
    118: (0, "Entirely positive current-product evaluation.", []),
    119: (0, "Acne and dryness problems concern prior products and improve with this one.", []),
    120: (0, "Cold sores are described as effectively treated by the product.", []),
    121: (0, "Grease, oiliness and breakouts are explicitly negated.", []),
    122: (0, "Swollen eyes from crying are a prior condition improved by the product.", []),
    123: (0, "Dryness and clogged pores are described as improved by the product.", []),
    124: (0, "Potential oily-skin mismatch is hypothetical; reviewer reports no own complaint.", []),
    125: (0, "Dryness from Accutane and another cleanser is avoided by the current product.", []),
    126: (0, "Oil traces are explicitly negated and the evaluation is positive.", []),
    127: (0, "Price is explicitly defended as worthwhile rather than presented as dissatisfaction.", []),
    128: (1, "Applying skincare after using the current tool can cause stinging.", ["reactivity"]),
    129: (0, "Grease and acne are explicitly avoided or improved by the product.", []),
    130: (0, "A prior breakout is described as cleared by the product.", []),
    131: (1, "Current serum is heavy and sticky, has not improved dark spots, and dries the skin.", ["sensory", "functional", "reactivity"]),
    132: (0, "Entirely positive current-product evaluation.", []),
    133: (0, "Irritation from other products is contrasted with no reaction to this one.", []),
    134: (0, "Cold-damaged lips are a prior problem improved by the product.", []),
    135: (0, "Entirely positive current-product evaluation.", []),
    136: (0, "Lip damage and dryness are prior conditions improved by the product.", []),
    137: (0, "Painful acne is a prior condition improved by the product.", []),
    138: (0, "Entirely positive current-product evaluation.", []),
    139: (1, "Reviewer identifies the current product's rose scent as a downside.", ["sensory"]),
    140: (1, "Current sunscreen can feel slightly greasy depending on skin moisture.", ["sensory"]),
    141: (0, "Allergic reaction came from another skincare line and was relieved by this product.", []),
    142: (1, "Current product's price caused substantial purchase hesitation.", ["value"]),
    143: (1, "Applying the current product to the whole body is difficult without assistance.", ["functional"]),
    144: (1, "Reviewer cannot detect the intended stress-relief effect.", ["functional"]),
    145: (0, "Eczema is a prior condition effectively prevented by the product.", []),
    146: (1, "No hyperpigmentation improvement is noticeable and the dropper repeatedly fails.", ["functional", "packaging"]),
    147: (0, "Entirely positive current-product evaluation.", []),
    148: (0, "Dryness is improved and irritation is explicitly negated.", []),
    149: (0, "Oiliness is explicitly negated and the evaluation is positive.", []),
    150: (0, "Retinoid peeling is a prior problem controlled by the product.", []),
})

LABELS.update({
    151: (0, "Entirely positive current-product evaluation.", []),
    152: (0, "Initial scepticism and delayed expectations resolve into a positive evaluation.", []),
    153: (0, "Dryness, peeling and scars are prior conditions improved by the product.", []),
    154: (0, "Entirely positive current-product evaluation.", []),
    155: (0, "Negative outcomes concern over-layering generally; current product is praised.", []),
    156: (0, "Entirely positive current-product evaluation.", []),
    157: (0, "Pilling occurs only when too much of another oil is used; no product complaint remains.", []),
    158: (0, "Entirely positive current-product evaluation.", []),
    159: (0, "Oily-skin warning is not based on a stated adverse experience with the product.", []),
    160: (1, "Current product is evaluated as nothing special.", ["functional"]),
    161: (0, "Allergic reaction came from another ingredient and was relieved by this product.", []),
    162: (1, "Current cleanser is unremarkable and not worth its price.", ["functional", "value"]),
    163: (0, "Irritation is explicitly negated and results are positive.", []),
    164: (0, "Painful pimple is a prior condition improved by the product.", []),
    165: (1, "Current product makes facial hyperpigmentation more visible for weeks.", ["functional"]),
    166: (0, "Dryness is a prior condition immediately improved by the product.", []),
    167: (0, "Dullness and uneven skin are prior conditions improved by the product.", []),
    168: (1, "Reviewer identifies a lingering sticky texture as the product's only downside.", ["sensory"]),
    169: (0, "Painful acne is a prior condition improved by the product.", []),
    170: (1, "Current cream has an unpleasant separated, liquid-and-curd texture.", ["sensory"]),
    171: (0, "Dry lips and ineffective prior products are contrasted with current-product success.", []),
    172: (1, "Current product has a harsh chemical smell.", ["sensory"]),
    173: (0, "Red spots are a prior concern concealed effectively by the product.", []),
    174: (0, "Entirely positive current-product evaluation.", []),
    175: (1, "Current product smells bad and causes pain during use.", ["sensory", "reactivity"]),
    176: (0, "Breakouts are described as effectively treated by the product.", []),
    177: (1, "Current product causes a brief stinging sensation.", ["reactivity"]),
    178: (0, "Reactions concern other lip products and are explicitly absent for this one.", []),
    179: (1, "Current product provides too little quantity for its price and has frustrating packaging.", ["value", "packaging"]),
    180: (0, "Sensitivity and mediocre results concern other whitening products; current one is praised.", []),
    181: (0, "Oiliness and dryness are explicitly avoided by the product.", []),
    182: (0, "Negative skin condition predates product use; available review text states no disappointment.", []),
    183: (0, "Breakouts and dry patches are prior problems avoided by the product.", []),
    184: (0, "Problems concern makeup wipes; current product removes makeup effectively.", []),
    185: (1, "Current product has no lasting effect and remains greasy without makeup.", ["functional", "sensory"]),
    186: (1, "Current pump design causes mess and product waste during normal use.", ["packaging"]),
    187: (1, "Current formula separates into oil and then causes breakouts.", ["functional", "reactivity"]),
    188: (0, "Entirely positive current-product evaluation.", []),
    189: (0, "Feared chalkiness is explicitly negated; longer-term effect is merely unobserved.", []),
    190: (0, "Negative words describe dirt removed by the product.", []),
    191: (1, "Reviewer dislikes the current product's smell.", ["sensory"]),
    192: (0, "Breakout concern is explicitly negated and results are positive.", []),
    193: (1, "Current product causes visible pinkness and slight irritation after use.", ["reactivity"]),
    194: (0, "Irritation concerns other formulations and is explicitly absent here.", []),
    195: (0, "Entirely positive current-product evaluation.", []),
    196: (0, "Retinol worsens rosacea generally; the reviewed cream reduces redness.", []),
    197: (1, "Current product fails to rejuvenate already dry lips.", ["functional"]),
    198: (0, "Allergy concerns other skincare products and is absent for this one.", []),
    199: (0, "Breakout occurred while the product was unavailable and cleared after reuse.", []),
    200: (0, "Breakouts are described as controlled by the product.", []),
})

# Full positive-case review after tightening the materiality boundary.
# Explicit value dissatisfaction remains eligible despite recommendation;
# minor or explicitly dismissed sensory caveats do not.
LABELS.update({
    17: (0, "Breakouts are transient and not clearly attributed as a remaining product problem; sold-out ordering difficulty is external.", []),
    31: (0, "Short-use uncertainty and absence of a wow effect do not establish a concrete product complaint.", []),
    32: (0, "Overall experience is excellent; limited comparator experience and manageable caveats do not establish core dissatisfaction.", []),
    45: (0, "Nothing special is a neutral assessment without a concrete unwanted product outcome.", []),
    62: (1, "No noticeable skin difference is a current performance complaint; a possibly defective single bottle is not coded as packaging dissatisfaction.", ["functional"]),
    68: (0, "Weird but explicitly mild smell is a minor caveat within a positive evaluation.", []),
    75: (0, "Everyday lip gloss is neutral and the scent is explicitly praised.", []),
    79: (0, "Odd smell is presented as the only minor caveat within a strongly positive, recommended experience.", []),
    86: (0, "Good results with a non-amazing effect and weird smell are mild caveats, not core dissatisfaction.", []),
    87: (0, "Price is acknowledged but explicitly offset by longevity and strong results.", []),
    88: (0, "Slight smell is explicitly not strong and does not undermine satisfaction.", []),
    96: (1, "Visible white residue requires a changed makeup technique and careful application.", ["functional"]),
    107: (0, "Product is called expensive but explicitly worth it, so no value dissatisfaction remains.", []),
    112: (0, "Preference for unscented is explicitly outweighed by results and does not establish dissatisfaction.", []),
    113: (1, "Sticky texture is explicitly accepted and not an issue; the pointless, wasteful scoop remains a packaging complaint.", ["packaging"]),
    128: (0, "Brief dissipating sting is explicitly dismissed within an unequivocal recommendation.", []),
    139: (0, "Reviewer says there is nothing to complain about and that the brief rose scent does not bother them.", []),
    140: (0, "Possible slight greasiness is conditional and hypothetical for oily skin; reviewer reports a positive experience.", []),
    160: (0, "Nothing special is a neutral assessment paired with positive durability and weight.", []),
    168: (0, "Sticky texture is explicitly said not to bother the reviewer and fades during the day.", []),
    177: (0, "Brief initial sting is explicitly separated from irritation and does not remain as dissatisfaction.", []),
    191: (0, "Mild smell dislike is a minor caveat within an otherwise successful product experience.", []),
})


def main() -> None:
    data = pd.read_csv(SOURCE)
    data.insert(0, "sample_id", range(1, len(data) + 1))
    data["manual_label"] = pd.Series(pd.NA, index=data.index, dtype="Int64")
    data["manual_reason"] = ""
    flag_columns = [
        "reactivity_flag",
        "sensory_flag",
        "functional_flag",
        "packaging_flag",
        "value_flag",
    ]
    for column in flag_columns:
        data[column] = pd.Series(pd.NA, index=data.index, dtype="Int64")
    data["review_status"] = "unlabelled"

    for sample_id, (label, reason, drivers) in LABELS.items():
        row_index = sample_id - 1
        data.at[row_index, "manual_label"] = label
        data.at[row_index, "manual_reason"] = reason
        for column in flag_columns:
            driver = column.removesuffix("_flag")
            data.at[row_index, column] = int(driver in drivers)
        data.at[row_index, "review_status"] = "labelled"

    data.to_csv(OUTPUT, index=False)
    labelled = data["review_status"].eq("labelled")
    positives = int(data.loc[labelled, "manual_label"].sum())
    validated = data.loc[labelled & data["manual_label"].eq(1)]
    positive_columns = [
        "sample_id",
        "rating",
        "vader_compound",
        "is_recommended",
        "skin_type",
        "brand_name",
        "product_name",
        "review_title",
        "review_text",
        "manual_label",
        "manual_reason",
        *flag_columns,
        "review_status",
    ]
    validated.loc[:, positive_columns].to_csv(POSITIVE_OUTPUT, index=False)
    flag_counts = {
        column: int(validated[column].sum()) for column in flag_columns
    }
    summary = {
        "sample_size": len(data),
        "labelled_reviews": int(labelled.sum()),
        "validated_hidden_dissatisfaction": positives,
        "manual_negative": int(labelled.sum()) - positives,
        "observed_precision": positives / int(labelled.sum()),
        "flag_counts": flag_counts,
        "multi_label_positive_reviews": int((validated[flag_columns].sum(axis=1) > 1).sum()),
        "total_driver_occurrences": int(validated[flag_columns].sum().sum()),
    }
    with SUMMARY_OUTPUT.open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, ensure_ascii=False, indent=2)
    print(f"Wrote {OUTPUT}")
    print(f"Wrote {POSITIVE_OUTPUT}")
    print(f"Wrote {SUMMARY_OUTPUT}")
    print(f"Labelled: {int(labelled.sum())}/{len(data)}")
    print(f"Positive: {positives}; Negative: {int(labelled.sum()) - positives}")


if __name__ == "__main__":
    main()
