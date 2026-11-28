LEARN-PATHWAY SAMPLE DATA: 300 STUDENTS, MODULE FFF
====================================================

WHAT THIS IS
Seven CSV files, ready for Learn-Pathway: click "Choose Data" and select this
.zip file (or any CSV file in the extracted folder), then "Run analysis".

  courses.csv              4 presentations of module FFF
  assessments.csv          52 assessments (TMA, CMA, Exam)
  vle.csv                  1,967 course-website materials
  studentInfo.csv          300 students
  studentRegistration.csv  300 registrations
  studentAssessment.csv    2,326 assessment submissions
  studentVle.csv           137,003 daily click records

WHY ONE MODULE (FFF)
- With 300 students, one module gives 150 students to learn from (2013) and
  150 to test on (2014), all on the same course design. Spreading 300 students
  over 7 modules would leave too few per course for fair 2013 -> 2014 testing.
- FFF is one of only three modules (BBB, DDD, FFF) taught in all four
  presentations (2013B, 2013J, 2014B, 2014J).
- FFF has the best planned-week information (53-57% of materials in 2013J,
  2014B and 2014J), which the app needs to compare students' routes with the
  intended course design. DDD has none; BBB has 16%.
- FFF uses the widest range of activity types (18), giving richer route maps.

HOW THE 300 WERE CHOSEN (random seed 42, so the selection can be repeated)
- 75 students from each presentation: 2013B, 2013J, 2014B, 2014J.
- Within each presentation, the mix of final results matches that presentation.
- One enrolment per student, so 300 different people.
- Only students still registered when the module started (the app would
  exclude earlier withdrawals anyway), so all 300 are analysed.

Final results: {'Pass': 130, 'Fail': 74, 'Withdrawn': 68, 'Distinction': 28}
Gender: {'M': 249, 'F': 51}   Disability: {'N': 268, 'Y': 32}
Age band: {'0-35': 228, '35-55': 71, '55<=': 1}

CLEANING APPLIED
- '?' markers replaced by empty (missing) values; spaces trimmed.
- IMD band '10-20' corrected to '10-20%' to match the other bands.
- Duplicate rows removed. Click records with zero or missing clicks removed.
- Repeated click records for the same student, material and day merged (summed).
- Only module FFF materials, assessments and presentations kept.
- File names and column names unchanged, exactly as the app expects.

RECOMMENDED SETTINGS IN THE APP
- Hidden states to test: from 2 to 5. (With 150 training students, 2-8 tends to
  produce near-duplicate patterns; 2-5 gave five clear, distinct patterns.)
- Include formal process models: ticked.
- Quick run: unticked for reported results.
Tested: a full analysis of this data completed in about 1 minute.

PLEASE NOTE
- 300 students suit demonstration, testing and a focused case study. Accuracy
  figures will have wide confidence intervals.
- The fairness audit needs at least 30 learners per group. In a 150-student test
  set most groups are smaller (FFF is mostly male), so recall ratios are not
  reported. Use more students if a full fairness analysis is needed.

SOURCE AND LICENCE
Derived from the Open University Learning Analytics Dataset, CC-BY 4.0:
Kuzilek, J., Hlosta, M. and Zdrahal, Z. (2017) 'Open University Learning
Analytics dataset', Scientific Data, 4, 170171.
