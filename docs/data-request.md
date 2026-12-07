# Data request for the clinic

What we need to build and validate outcome estimates. Everything is de-identified
before it leaves the clinic: no names, ID numbers, phone numbers or full-face photos.

## 1. Patient table (one row per patient)

| Field | Example | Notes |
|---|---|---|
| patient_id | P0193 | Clinic's internal code, not the ID number |
| sex | m / f | |
| age at first session | 34 | |
| diagnosis | aga / te / aa / unk | From the trichological diagnosis |
| stage | N3, L2 | Norwood (men) or Ludwig (women) |
| thinning duration | 2-5 y | Bucket is fine |
| protocol | prp / iprf / prpmn / iprfmn | |
| home care adherence | none / some / daily | Clinician's judgement |
| other treatments | minoxidil, finasteride, supplements | Important confounders |

## 2. Visit log (one row per visit)

Date, patient_id, what was done (session type), and any measurement taken:
trichoscopy hair count per cm² at a fixed site, mean shaft width.

## 3. Photos

- Every photo with its patient_id and date.
- Ideally the same views at every visit: top of head, crown, front hairline, each temple.
- Trichoscope images if they exist: they give the most reliable numbers.

## 4. Patients who stopped treatment

Any follow-up after stopping is gold: it tells us how fast results fade and so how
often maintenance is needed.

## 5. Consent

Written consent from each patient for their photos and data to be used to build and
improve the tool, including processing by the chosen image-model provider.

## First milestone (2-3 weeks)

Audit what exists: how many patients have usable before/after pairs, how consistent
the photos are, and whether trichoscopy counts were recorded. The answer decides
whether we can train on history or must start with a capture protocol.
