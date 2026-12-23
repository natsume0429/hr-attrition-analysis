# EDA summary (synthetic data)

- Employees: 1500
- Leavers: 302 (attrition rate 20.1%)

## Attrition rate by department

| department | employees | leavers | attrition_rate |
| --- | --- | --- | --- |
| Sales | 336 | 93 | 27.7 |
| Engineering | 449 | 98 | 21.8 |
| Operations | 263 | 46 | 17.5 |
| Human Resources | 110 | 18 | 16.4 |
| Customer Support | 217 | 30 | 13.8 |
| Finance | 125 | 17 | 13.6 |

## Attrition rate by monthly overtime hours

| overtime_hours_month | employees | leavers | attrition_rate |
| --- | --- | --- | --- |
| 0-10 | 181 | 14 | 7.7 |
| 10-20 | 357 | 44 | 12.3 |
| 20-30 | 423 | 82 | 19.4 |
| 30-45 | 433 | 124 | 28.6 |
| 45-80 | 106 | 38 | 35.8 |

## Attrition rate by job satisfaction (1-5)

| job_satisfaction | employees | leavers | attrition_rate |
| --- | --- | --- | --- |
| 1 | 36 | 16 | 44.4 |
| 2 | 279 | 93 | 33.3 |
| 3 | 655 | 126 | 19.2 |
| 4 | 425 | 55 | 12.9 |
| 5 | 105 | 12 | 11.4 |

## Attrition rate by tenure (years)

| tenure_years | employees | leavers | attrition_rate |
| --- | --- | --- | --- |
| 0-1 | 206 | 37 | 18 |
| 1-3 | 476 | 107 | 22.5 |
| 3-5 | 365 | 78 | 21.4 |
| 5-10 | 391 | 70 | 17.9 |
| 10-25 | 62 | 10 | 16.1 |

## Correlation with attrition

|  | correlation |
| --- | --- |
| overtime_hours_month | 0.22 |
| job_satisfaction | -0.191 |
| work_life_balance | -0.153 |
| engagement_score | -0.131 |
| commute_minutes | 0.076 |
| years_since_promotion | 0.059 |
| tenure_years | -0.048 |
| remote_days_week | -0.047 |
| job_level | -0.025 |
| performance_rating | 0.013 |
| monthly_salary_jpy | 0.012 |
| age | 0.005 |
| training_hours_year | -0.004 |

Note: all data is simulated. These patterns reflect the generator's
assumptions and must not be read as evidence about real employees.
