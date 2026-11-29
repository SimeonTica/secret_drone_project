# Diagnosis pipeline (plan, 2026-11-26)

```
satellite -> flags fields / zones
  -> mission 1: Mavic 3M multispectral map -> anomaly spots + rule-based cause guess
     (waterlogging, compaction, sprayer stripes, hail, nitrogen, drought ...)
    -> mission 2: auto waypoint KMZ, RGB close-ups at 3-5 m of each spot
      -> disease / pest-damage model (crop known)
         -> "unknown" -> Claude (photo + context) or another agent
           -> agronomist confirms / corrects -> labels -> retrain
```

## Model
- Trained on the public field datasets in `RGB_Symptom_Datasets.md` (commercial licence, disease named; pest damage sets too).
- The crop is always known: only that crop's classes are valid.

## "Unknown" = any of
1. Top-class confidence below a threshold.
2. The predicted class does not occur on that crop.
3. An "other" class, trained on images the model should not name: healthy leaves, deficiencies, held-out diseases.

A single trained "unknown" class is not enough: a classifier is confidently wrong on things it never saw (drought, herbicide damage, Romanian diseases missing from the data).

## Threshold and test
- Tune and test on images like ours, from a source not used in training: maize NLB drone images, soybean MH-SoyaHealthVision UAV, Peru potato taken from 1.5 m.
- Report: share of spots the model answers, accuracy on those (target >= 90 %), Claude's accuracy on the rest.
- Run Claude alone on the same test set. If Claude is clearly better, Claude goes first and the model waits for our own labels.

## Claude step
- Input: photo + crop, growth stage, date, region, recent weather, the spot's spectral pattern and the rule's guess.
- Output (structured): cause, confidence, alternatives, what to check on the ground.
- Needs internet (run on the laptop after the flight or back at the office); one API call per spot; client terms must allow sending farm images to the API.
- Low confidence goes to the agronomist, never to the client as a diagnosis.

## Known gap
Near-domain test data exists only for maize, soybean and potato. For wheat, sunflower and rapeseed the threshold is unverified until our own photos exist.
