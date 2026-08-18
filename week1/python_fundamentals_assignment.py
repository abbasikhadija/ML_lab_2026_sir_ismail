import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# =====================================================================
# SECTION A — PYTHON BASICS
# =====================================================================
print("--- SECTION A: PYTHON BASICS ---")

# Q1: Swap two variables without a third variable
a, b = 5, 10
a, b = b, a
print(f"Q1: Swapped values: a = {a}, b = {b}")

# Q2: Prime number checker
def is_prime(n: int) -> bool:
    if n < 2:
        return False
    for i in range(2, int(n**0.5) + 1):
        if n % i == 0:
            return False
    return True

print(f"Q2: Is 17 prime? {is_prime(17)} | Is 20 prime? {is_prime(20)}")

# Q3: Fibonacci sequence up to n terms
def print_fibonacci(n: int) -> None:
    print(f"Q3: Fibonacci ({n} terms): ", end="")
    curr_a, curr_b = 0, 1
    for _ in range(n):
        print(curr_a, end=" ")
        curr_a, curr_b = curr_b, curr_a + curr_b
    print()

print_fibonacci(8)

# Q4: Remove duplicates preserving order
def remove_duplicates(nums: list) -> list:
    return list(dict.fromkeys(nums))

sample_nums = [1, 3, 2, 3, 4, 1, 5, 2]
print(f"Q4: Preserved duplicates removal: {remove_duplicates(sample_nums)}")

# Q5: Multiply arbitrary arguments
def multiply(*args: float) -> float:
    result = 1
    for num in args:
        result *= num
    return result

print(f"Q5: Multiply(2, 3, 4, 5) = {multiply(2, 3, 4, 5)}")

# Q6: Character frequency dictionary comprehension
text = "hello world"
char_freq = {char: text.count(char) for char in set(text)}
print(f"Q6: Character frequencies: {char_freq}")

# Q7: Highest paid employee
employees = [
    {"name": "Alice", "department": "HR", "salary": 50000},
    {"name": "Bob", "department": "Tech", "salary": 85000},
    {"name": "Charlie", "department": "Sales", "salary": 62000},
]
highest_paid = max(employees, key=lambda emp: emp["salary"])
print(f"Q7: Highest paid employee: {highest_paid}")

# Q8: Extract odd numbers using filter() and lambda
nums_list = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
odd_nums = list(filter(lambda x: x % 2 != 0, nums_list))
print(f"Q8: Odd numbers: {odd_nums}\n")


# =====================================================================
# SECTION B — NUMPY
# =====================================================================
print("--- SECTION B: NUMPY ---")

# Q9: Reshape 1D array (1 to 30) into 5x6
arr_5x6 = np.arange(1, 31).reshape(5, 6)
print(f"Q9: Reshaped 5x6 Array:\n{arr_5x6}")

# Q10: 6x6 identity matrix with custom diagonal values
mat_6x6 = np.eye(6)
np.fill_diagonal(mat_6x6, [1, 2, 3, 4, 5, 6])
print(f"Q10: Custom 6x6 Identity Matrix:\n{mat_6x6}")

# Q11: Random array statistics
random_arr = np.random.randint(1, 101, size=25)
print(f"Q11: Sum = {np.sum(random_arr)}, Mean = {np.mean(random_arr):.2f}, Std Dev = {np.std(random_arr):.2f}")

# Q12: 4x4 matrix diagonal sum
arr_4x4 = np.array([
    [10, 2, 3, 4],
    [5, 20, 7, 8],
    [9, 10, 30, 12],
    [13, 14, 15, 40]
])
diag_elements = np.diag(arr_4x4)
print(f"Q12: Diagonal elements: {diag_elements}, Sum: {np.sum(diag_elements)}")

# Q13: Element-wise vs Matrix multiplication
mat_A = np.array([[1, 2], [3, 4]])
mat_B = np.array([[5, 6], [7, 8]])
print(f"Q13:\nElement-wise (*):\n{mat_A * mat_B}\nMatrix (@):\n{mat_A @ mat_B}")

# Q14: Daily temperatures boolean masking
temps = np.random.randint(25, 42, size=30)
hot_days = temps[temps > 35]
print(f"Q14: Days above 35°C ({len(hot_days)} total): {hot_days}")

# Q15: Min-Max normalization
sample_arr = np.array([10, 20, 30, 40, 50])
normalized = (sample_arr - sample_arr.min()) / (sample_arr.max() - sample_arr.min())
print(f"Q15: Normalized array: {normalized}")

# Q16: Student marks aggregation (5 students x 3 subjects)
marks_matrix = np.array([
    [85, 90, 78],
    [60, 65, 70],
    [92, 88, 95],
    [40, 55, 50],
    [75, 80, 85]
])
student_totals = marks_matrix.sum(axis=1)
student_averages = marks_matrix.mean(axis=1)
print(f"Q16: Student Totals: {student_totals} | Averages: {np.round(student_averages, 2)}")

# Q17: Replace even numbers with -1
even_odd_arr = np.array([1, 2, 3, 4, 5, 6, 7, 8])
replaced_arr = np.where(even_odd_arr % 2 == 0, -1, even_odd_arr)
print(f"Q17: Replaced even numbers: {replaced_arr}\n")


# =====================================================================
# SECTION C — PANDAS
# =====================================================================
print("--- SECTION C: PANDAS ---")

# Q18: DataFrame creation & describe()
df_students = pd.DataFrame({
    'student_id': [101, 102, 103, 104, 105, 106, 107, 108],
    'name': ['Alice', 'Bob', 'Charlie', 'David', 'Eve', 'Frank', 'Grace', 'Heidi'],
    'section': ['A', 'B', 'A', 'B', 'A', 'C', 'B', 'C'],
    'marks': [85, 42, 90, 48, 76, 60, 35, 88]
})
print("Q18: Summary Statistics:\n", df_students.describe())

# Q19: Handling missing values (simulated CSV workload)
df_missing = pd.DataFrame({
    'A': [10.0, np.nan, 30.0, 40.0],
    'B': [np.nan, 2.0, np.nan, 8.0],
    'C': ['X', 'Y', 'Z', 'W']
})
print("\nQ19: Missing values per column before fill:\n", df_missing.isnull().sum())
num_cols = df_missing.select_dtypes(include=['number']).columns
df_missing[num_cols] = df_missing[num_cols].fillna(df_missing[num_cols].mean())
print("DataFrame after filling numeric missing values with mean:\n", df_missing)

# Q20: Filter rows with .loc
low_marks = df_students.loc[df_students['marks'] < 50, ['name', 'marks']]
print("\nQ20: Students with marks < 50:\n", low_marks)

# Q21: Groupby section aggregation
section_summary = df_students.groupby('section')['marks'].agg(['mean', 'max'])
print("\nQ21: Section-wise Mean and Max marks:\n", section_summary)

# Q22: Merge students and attendance dataframes
df_attendance = pd.DataFrame({
    'student_id': [101, 102, 103, 104, 105, 106, 107, 108],
    'attendance': [90, 80, 65, 70, 95, 85, 60, 78]
})
merged_df = pd.merge(df_students, df_attendance, on='student_id')
low_attendance_students = merged_df[merged_df['attendance'] < 75]
print("\nQ22: Students with attendance < 75%:\n", low_attendance_students[['name', 'attendance']])


# =====================================================================
# SECTION D — MATPLOTLIB
# =====================================================================
print("\n--- SECTION D: MATPLOTLIB ---")
print("Rendering plots...")

# Q23: Bar chart of average marks per section
plt.figure(figsize=(6, 4))
plt.bar(section_summary.index, section_summary['mean'], color='teal', edgecolor='black')
plt.title('Average Marks per Section')
plt.xlabel('Section')
plt.ylabel('Average Marks')
plt.grid(axis='y', linestyle='--', alpha=0.7)
plt.show()

# Q24: Histogram of student marks
plt.figure(figsize=(6, 4))
plt.hist(df_students['marks'], bins=5, color='coral', edgecolor='black')
plt.title('Distribution of Student Marks')
plt.xlabel('Marks')
plt.ylabel('Frequency')
plt.show()
# Description: The dataset shows a bi-modal distribution clustered around lower scores (35–50) and higher performance tiers (75–90).

# Q25: 1x2 Subplot (Line plot and Scatter plot)
fig, axes = plt.subplots(1, 2, figsize=(12, 4))

# Subplot 1: Line plot
days = np.arange(1, 11)
temp_trend = np.array([12, 15, 14, 18, 22, 21, 25, 28, 30, 35])
axes[0].plot(days, temp_trend, marker='o', color='navy', linestyle='-')
axes[0].set_title('10-Day Temperature Trend')
axes[0].set_xlabel('Day')
axes[0].set_ylabel('Temperature (°C)')

# Subplot 2: Scatter plot
axes[1].scatter(merged_df['marks'], merged_df['attendance'], color='darkmagenta', alpha=0.8)
axes[1].set_title('Marks vs Attendance')
axes[1].set_xlabel('Marks')
axes[1].set_ylabel('Attendance (%)')

plt.tight_layout()
plt.show()