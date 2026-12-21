students = {
    101: {"Name": "Ayesha Khan", "Major": "Computer Science", "Grades": [88, 92, 79, 95]},
    102: {"Name": "Bilal Ahmed", "Major": "Electrical Engineering", "Grades": [72, 65, 80, 70]},
    103: {"Name": "Sara Malik", "Major": "Computer Science", "Grades": [91, 94, 97, 89]},
    104: {"Name": "Hamza Ali", "Major": "Mathematics", "Grades": [85, 78, 90, 82]},
    105: {"Name": "Zainab Raza", "Major": "Electrical Engineering", "Grades": [93, 88, 91, 96]},
    106: {"Name": "Omar Farooq", "Major": "Mathematics", "Grades": []},
}


def average(grades):
    return sum(grades) / len(grades) if grades else 0.0


def top_student(records):
    best_id = max(records, key=lambda sid: average(records[sid]["Grades"]))
    return records[best_id]["Name"], average(records[best_id]["Grades"])


def search_by_major(records, major):
    found = [(sid, d) for sid, d in records.items() if d["Major"].lower() == major.lower()]
    if not found:
        print(f"No students enrolled in {major}")
        return found
    print(f"Students enrolled in {major}:")
    for sid, d in found:
        print(f"  ID {sid}: {d['Name']} (average {average(d['Grades']):.2f})")
    return found


for sid, d in students.items():
    print(f"ID {sid}: {d['Name']:<12} {d['Major']:<24} grades {d['Grades']} average {average(d['Grades']):.2f}")
print()
name, avg = top_student(students)
print(f"Highest average grade: {name} ({avg:.2f})")
print()
search_by_major(students, "Computer Science")
print()
search_by_major(students, "mathematics")
print()
search_by_major(students, "Physics")
