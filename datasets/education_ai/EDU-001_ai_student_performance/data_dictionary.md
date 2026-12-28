# Data dictionary: AI Usage & Student Academic Performance (EDU-001)

`train.csv` and `test.csv` have the same 34 columns in this order. Ranges are the limits enforced by
validation. "Missing" is the share of blank cells across both files.

All values are synthetic. Features describe the student up to mid-term; `final_gpa` is the end-of-year
result.

**Reading the files.** Blank cells are missing values. Students who do not use AI have the text values
`no_tool` and `no_ai_use`, which are categories and not missing data. Integer columns with blanks are
read by pandas as floats.

## Demographics and academic background

| Column | Type | Range or values | Missing | Description |
|---|---|---|---|---|
| `student_id` | text | `EDU001-000001` … | 0% | Unique id with no meaning. Do not use as a feature. |
| `age` | integer | 17–60 years | 0% | Age in years. About 12% are mature students. |
| `study_field` | categorical | `computer_science`, `engineering`, `business`, `health_sciences`, `natural_sciences`, `social_sciences`, `humanities`, `arts_design` | 0% | Academic discipline. |
| `study_year` | ordinal integer | 1–5 | 0% | Current year of study. |
| `prior_gpa` | numeric | 0–4 | 3.2% | GPA before the current year. |
| `academic_experience` | ordinal | `beginner` < `intermediate` < `advanced` | 0% | Overall experience with academic study. Rises with study year and mature entry. |
| `learning_style` | categorical | `visual`, `auditory`, `reading_writing`, `kinesthetic` | 5.2% | Stated preference. Has no effect on any outcome. |

## AI usage behavior

| Column | Type | Range or values | Missing | Description |
|---|---|---|---|---|
| `ai_tool_preference` | categorical | `general_chatbot`, `coding_assistant`, `writing_assistant`, `ai_search`, `math_solver`, `no_tool` | 0% | Type of AI tool used most. |
| `ai_usage_frequency` | ordinal | `never` < `rarely` < `weekly` < `several_times_a_week` < `daily` | 0% | How often AI is used. `never` marks non-users in every AI column. |
| `daily_ai_usage_minutes` | integer | 0–300 | 3.7% | Self-reported average minutes per day for any purpose, rounded to 5. 0 for non-users. |
| `ai_use_case` | categorical | `concept_explanation`, `essay_writing`, `coding_help`, `problem_solving`, `research_summary`, `exam_preparation`, `no_ai_use` | 0% | The **task** AI is used for most. |
| `ai_dependency_score` | numeric | 0–100 | 3.0% | Reliance on AI to complete work. 0 for non-users. |
| `ai_output_verification_rate` | numeric | 0–100% | 18.8% | Share of AI output the student checks. Always blank for non-users (15.4% of rows). |
| `ai_usage_purpose` | categorical | `learning_support`, `answer_generation`, `productivity`, `exploration`, `no_ai_use` | 0% | The **strategy** behind AI use: the largest part of the student's mix. |

## Study habits and learning behavior

| Column | Type | Range or values | Missing | Description |
|---|---|---|---|---|
| `weekly_study_hours` | numeric | 1–70 hours | 0% | Self-reported study time per week outside class, rounded to 0.5. |
| `independent_study_hours` | numeric | 0–70 hours | 4.9% | Part of `weekly_study_hours` spent without AI or an instructor. Never larger than the total. |
| `study_consistency` | numeric | 0–100 | 0% | Regularity of study. Higher is more regular. |
| `assignment_completion_time` | numeric | 0.5–40 hours | 5.1% | Average time to complete one assignment. |
| `procrastination_score` | numeric | 1–10 | 0% | Higher means more procrastination. |
| `attendance_rate` | numeric | 0–100% | 2.1% | Share of classes attended. |
| `learning_engagement` | numeric | 0–100 | 0% | Active participation in learning. |

## Academic performance (mid-term)

| Column | Type | Range or values | Missing | Description |
|---|---|---|---|---|
| `assignment_score` | numeric | 0–100 | 0% | Average assignment mark. Raised by AI-generated answers. |
| `exam_score` | numeric | 0–100 | 0% | Mid-term exam mark, taken without AI. Lowered by strong AI dependency. |
| `project_score` | numeric | 0–100 | 4.5% | Project mark. Partly raised by AI-generated answers. |
| `critical_thinking_score` | numeric | 0–100 | 0% | Assessment of critical thinking. |
| `problem_solving_score` | numeric | 0–100 | 0% | Assessment of independent problem solving. |
| `academic_progress` | numeric | 0–100 | 0% | Progress through the year's learning goals at mid-term. |

## Wellbeing and motivation

| Column | Type | Range or values | Missing | Description |
|---|---|---|---|---|
| `motivation_score` | numeric | 1–10 | 4.4% | Self-reported motivation. |
| `stress_level` | ordinal integer | 1 (very low) – 5 (very high) | 5.4% | Self-reported stress. Blank more often when high. |
| `sleep_hours` | numeric | 3–11 hours | 7.0% | Average sleep per night. |
| `academic_satisfaction` | ordinal integer | 1 (very low) – 5 (very high) | 7.5% | Satisfaction with studies. |
| `self_confidence` | numeric | 1–10 | 4.6% | Confidence in own academic ability. |
| `perceived_learning_effectiveness` | numeric | 1–10 | 6.4% | How well the student thinks they are learning. Raised by AI-generated answers beyond actual learning. |

## Target

| Column | Type | Range or values | Missing | Description |
|---|---|---|---|---|
| `final_gpa` | numeric | 0–4 | 0% | End-of-year grade point average. |

## Rules that always hold

- `independent_study_hours` ≤ `weekly_study_hours`
- `age` ≥ `study_year` + 16
- When `ai_usage_frequency` is `never`: `ai_usage_purpose` and `ai_use_case` are `no_ai_use`,
  `ai_tool_preference` is `no_tool`, minutes and dependency are 0 (or blank), and the verification rate
  is blank. For everyone else, these columns hold other values and reported minutes are above 0.
