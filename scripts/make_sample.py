"""Generate the made-up SAMPLE rulebook in data/sample/ (2 PDFs + 1 TXT). Not real college rules."""
from pathlib import Path
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import PageBreak, Paragraph, SimpleDocTemplate

OUT = Path(__file__).resolve().parent.parent / "data" / "sample"

# file -> pages -> clauses. Each page ends up around 250-300 words.
ATTENDANCE = [
    [
        "1.1 SAMPLE Attendance Regulations. This document is a made-up sample and is not an official rulebook of any institute.",
        "1.2 A student must attend at least 75 percent of the classes held in each course during a semester to be eligible to sit for the end semester examination in that course.",
        "1.3 Attendance is counted separately for lectures, tutorials and laboratory sessions. A laboratory course such as CS-302 Database Lab requires 80 percent attendance in laboratory sessions.",
        "1.4 A student whose attendance is between 65 percent and 75 percent in a course may apply for condonation of shortage. The application must be submitted to the Head of Department within seven days of the notice of shortage.",
        "1.5 A condonation fee of Rs 500 per course is payable. Condonation is granted at most twice during the entire programme of study.",
        "1.6 Attendance below 65 percent cannot be condoned. The student is detained in that course and must repeat it when next offered, with fresh attendance.",
        "1.7 Faculty must upload attendance to the portal by the fifth working day of each month. Corrections after the tenth day need written approval of the Head of Department.",
    ],
    [
        "2.1 Medical leave. A student absent for medical reasons must submit a certificate from a registered medical practitioner within five days of resuming classes.",
        "2.2 Absence of up to ten days certified as medical leave is excluded from the count of classes held, so it does not reduce the attendance percentage of the student.",
        "2.3 Absence for representing the institute in sports, cultural or technical events is treated as on-duty leave when approved in advance by the Dean of Student Affairs. Such days are counted as present, up to fifteen days per semester.",
        "2.4 Students who join late due to a delay in admission counselling are given attendance credit from the date of the institute's reporting notice, not from the first day of the semester.",
        "2.5 Compassionate leave of up to seven days is granted on the death of a parent, sibling or guardian. A written request with proof must be given to the Course Coordinator.",
        "2.6 Any false attendance claim, including proxy attendance, is punishable under clause 9.4 of the Discipline Regulations, and may lead to a fine, suspension for one semester or both.",
        "2.7 The Attendance Committee meets every semester to review disputed cases. The decision of the committee is final.",
    ],
]

EXAMS = [
    [
        "1.1 SAMPLE Examination Regulations. This document is a made-up sample and is not an official rulebook of any institute.",
        "1.2 Each course is evaluated through continuous assessment worth 40 marks and an end semester examination worth 60 marks. A student must score at least 40 percent overall and at least 35 percent in the end semester examination to pass.",
        "1.3 Continuous assessment consists of two mid semester tests of 15 marks each and assignments or quizzes worth 10 marks. The better of the two mid semester tests is not taken; both are counted.",
        "1.4 The grading scale is: O for 90 and above, A+ for 80 to 89, A for 70 to 79, B+ for 60 to 69, B for 50 to 59, C for 40 to 49 and F below 40. Grade point values for O, A+, A, B+, B and C are 10, 9, 8, 7, 6 and 5 respectively.",
        "1.5 The Semester Grade Point Average, called SGPA, is the credit weighted mean of the grade points obtained in all courses of the semester. The Cumulative Grade Point Average, called CGPA, is computed over all completed semesters.",
        "1.6 To receive the degree a student must have a CGPA of at least 5.0 and must have cleared all courses, including the mandatory course HU-101 Professional Ethics.",
        "1.7 Hall tickets are issued only to students who are eligible under the Attendance Regulations and who have cleared all dues. A student may not enter the examination hall without the hall ticket and the institute identity card.",
    ],
    [
        "2.1 Re-evaluation. A student may apply for re-evaluation of an end semester answer script within ten days of the declaration of results by paying a fee of Rs 1000 per course.",
        "2.2 If re-evaluation changes the marks by more than ten percent of the maximum marks, a third examiner evaluates the script and the average of the two closest marks is taken as final.",
        "2.3 A student who fails a course may appear in the supplementary examination held within thirty days of the declaration of results. The continuous assessment marks are carried forward.",
        "2.4 A student with backlogs in more than four courses at the end of an academic year is not promoted to the next year and must repeat the year, subject to clause 2.5.",
        "2.5 A student may repeat a year only once during the programme. The maximum duration for completing a four year programme is eight years from the date of admission.",
        "2.6 Use of unfair means in an examination, including carrying a mobile phone or written material, results in cancellation of that paper. Repeated offences lead to cancellation of the whole semester and may lead to expulsion.",
        "2.7 Questions about the examination schedule should be sent to the Controller of Examinations, whose office is open from 10 am to 4 pm on working days.",
    ],
]

HOSTEL = [
    [
        "1.1 SAMPLE Hostel Rules. This document is a made-up sample and is not an official rulebook of any institute.",
        "1.2 Hostel rooms are allotted at the start of each academic year based on a merit list, with priority to first year students and students from outside the city. Allotment is valid for one academic year only.",
        "1.3 The hostel fee is Rs 42000 per year, payable in two instalments. A refundable security deposit of Rs 5000 is collected at the time of first allotment and is returned at the time of vacating the room.",
        "1.4 The mess is run by a student committee under the supervision of the Warden. Mess charges are Rs 3200 per month and are billed with a rebate of Rs 100 for each full day of absence when informed in advance.",
        "1.5 Students must be inside the hostel by 10 pm. Late entry is permitted until 11 pm with an entry in the late register. Entry after 11 pm needs written permission of the Warden.",
        "1.6 Visitors are allowed only in the visitors room between 4 pm and 7 pm. Visitors may not enter the residential floors under any circumstance.",
        "1.7 Ragging in any form is strictly prohibited and is a criminal offence. Complaints may be made to the Anti Ragging Committee, and the identity of the complainant is kept confidential.",
    ],
    [
        "2.1 Electrical appliances such as heaters, induction cooktops and air coolers are not allowed in rooms. Laptops, phone chargers and table lamps rated below 60 watts are allowed.",
        "2.2 Damage to hostel property is recovered from the occupants of the room. If the person responsible cannot be identified, the cost is shared by all residents of the floor.",
        "2.3 Students must vacate the hostel within three days of the last examination of the semester, unless they have permission to stay for a project or a summer course from the Dean of Student Affairs.",
        "2.4 Smoking, alcohol and other intoxicants are banned within the hostel and the campus. A first offence leads to a fine of Rs 2000 and a letter to parents. A second offence leads to cancellation of the hostel allotment.",
        "2.5 Room change requests are considered only in the first two weeks of the semester and only when a vacant room is available. Swapping rooms among students without approval is not allowed.",
        "2.6 In a medical emergency, the Warden arranges transport to the nearest hospital. The first aid room in the hostel is staffed by a nurse from 8 am to 8 pm.",
        "2.7 Complaints about food, cleanliness or maintenance should be written in the complaint register kept at the hostel office. The Warden responds within three working days.",
    ],
]


def pdf(name: str, pages: list[list[str]]) -> None:
    style = getSampleStyleSheet()["BodyText"]
    story = []
    for i, clauses in enumerate(pages):
        story += [Paragraph(c, style) for c in clauses]
        if i < len(pages) - 1:
            story.append(PageBreak())
    SimpleDocTemplate(str(OUT / name), pagesize=A4).build(story)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    pdf("sample_attendance.pdf", ATTENDANCE)
    pdf("sample_exams.pdf", EXAMS)
    # TXT: pages separated by form feed (\f), the same convention extract.py reads.
    (OUT / "sample_hostel.txt").write_text(
        "\f".join("\n\n".join(p) for p in HOSTEL), encoding="utf-8"
    )
