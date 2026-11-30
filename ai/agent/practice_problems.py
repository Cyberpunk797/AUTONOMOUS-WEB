"""Additional C practice problems, reference repairs, and behavioral contracts.

These are authored teaching examples. A reference repair is not an AI-generated
answer. Each pair keeps the same public API and shares an acceptance test.
"""

PRACTICE_PROBLEMS = {
    "array_access": {
        "title": "Array bounds and negative indices", "cwe": "CWE-125", "difficulty": "Beginner",
        "summary": "The reader ignores the logical array length and writes through unchecked pointers.",
        "repair_explanation": "Validate both pointers and reject negative or out-of-range indices before reading. Leave the output unchanged on failure.",
        "objective": "Read a C array element with pointer and signed-index validation.",
        "target_filename": "array_access.c", "test_filename": "test_array_access.c",
        "initial_vulnerable_code": """int read_value(const int *values, size_t count, int index, int *out) {
    *out = values[index];
    return 0;
}
""",
        "repaired_secure_code": """int read_value(const int *values, size_t count, int index, int *out) {
    if (values == NULL || out == NULL || index < 0 || (size_t)index >= count) {
        return -1;
    }
    *out = values[index];
    return 0;
}
""",
        "c_test": """int main(void) {
    const int values[] = {10, 20, 30};
    int out = 99;
    assert(read_value(values, 2, 1, &out) == 0 && out == 20);
    assert(read_value(values, 2, 2, &out) == -1 && out == 20);
    assert(read_value(values, 3, -1, &out) == -1);
    assert(read_value(values, 0, 0, &out) == -1);
    assert(read_value(NULL, 3, 0, &out) == -1);
    assert(read_value(values, 3, 0, NULL) == -1);
    puts("array_access: normal, logical bounds, negative index and null cases passed");
    return 0;
}
""",
    },
    "checked_divide": {
        "title": "Division by zero and signed overflow", "cwe": "CWE-369 / CWE-190", "difficulty": "Beginner",
        "summary": "Integer division can fail for zero divisors and for INT_MIN divided by -1.",
        "repair_explanation": "Reject a null result pointer, zero divisor, and the unrepresentable INT_MIN / -1 quotient before evaluating division.",
        "objective": "Implement checked signed C integer division.",
        "target_filename": "checked_divide.c", "test_filename": "test_checked_divide.c",
        "initial_vulnerable_code": """int checked_divide(int left, int right, int *out) {
    *out = left / right;
    return 0;
}
""",
        "repaired_secure_code": """int checked_divide(int left, int right, int *out) {
    if (out == NULL || right == 0 || (left == INT_MIN && right == -1)) {
        return -1;
    }
    *out = left / right;
    return 0;
}
""",
        "c_test": """int main(void) {
    int out = 0;
    assert(checked_divide(7, 2, &out) == 0 && out == 3);
    assert(checked_divide(-7, 2, &out) == 0 && out == -3);
    assert(checked_divide(0, 5, &out) == 0 && out == 0);
    assert(checked_divide(1, 0, &out) == -1);
    assert(checked_divide(INT_MIN, -1, &out) == -1);
    assert(checked_divide(INT_MIN, 1, &out) == 0 && out == INT_MIN);
    assert(checked_divide(1, 1, NULL) == -1);
    puts("checked_divide: normal, zero divisor, overflow and null cases passed");
    return 0;
}
""",
    },
    "checked_add": {
        "title": "Signed integer addition overflow", "cwe": "CWE-190", "difficulty": "Intermediate",
        "summary": "The function adds signed integers before checking whether their sum fits in int.",
        "repair_explanation": "Use INT_MAX and INT_MIN subtraction guards before addition, then write the result only when representable.",
        "objective": "Add signed C integers without evaluating an overflowing expression.",
        "target_filename": "checked_add.c", "test_filename": "test_checked_add.c",
        "initial_vulnerable_code": """int checked_add(int left, int right, int *out) {
    *out = left + right;
    return 0;
}
""",
        "repaired_secure_code": """int checked_add(int left, int right, int *out) {
    if (out == NULL || (right > 0 && left > INT_MAX - right) ||
        (right < 0 && left < INT_MIN - right)) {
        return -1;
    }
    *out = left + right;
    return 0;
}
""",
        "c_test": """int main(void) {
    int out = 0;
    assert(checked_add(10, 20, &out) == 0 && out == 30);
    assert(checked_add(-10, 3, &out) == 0 && out == -7);
    assert(checked_add(INT_MAX, 0, &out) == 0 && out == INT_MAX);
    assert(checked_add(INT_MAX, 1, &out) == -1 && out == INT_MAX);
    assert(checked_add(INT_MIN, -1, &out) == -1);
    assert(checked_add(INT_MIN, 1, &out) == 0 && out == INT_MIN + 1);
    assert(checked_add(1, 2, NULL) == -1);
    puts("checked_add: ordinary sums, both overflow bounds and null cases passed");
    return 0;
}
""",
    },
    "bounded_copy": {
        "title": "String truncation and missing termination", "cwe": "CWE-170", "difficulty": "Intermediate",
        "summary": "strncpy can fill the destination without writing a null terminator, while this function always reports success.",
        "repair_explanation": "Check the input and capacity, reserve a byte for the terminator, and reject oversized strings instead of silently truncating. Source and destination must not overlap.",
        "objective": "Copy a non-overlapping C string with explicit truncation errors.",
        "target_filename": "bounded_copy.c", "test_filename": "test_bounded_copy.c",
        "initial_vulnerable_code": """int copy_text(const char *input, char *out, size_t capacity) {
    strncpy(out, input, capacity);
    return 0;
}
""",
        "repaired_secure_code": r"""int copy_text(const char *input, char *out, size_t capacity) {
    size_t length = 0;
    if (input == NULL || out == NULL || capacity == 0) return -1;
    while (input[length] != '\0') {
        if (length >= capacity - 1) {
            out[0] = '\0';
            return -1;
        }
        ++length;
    }
    memcpy(out, input, length + 1);
    return 0;
}
""",
        "c_test": r"""int main(void) {
    char out[8];
    assert(copy_text("alex", out, 5) == 0 && strcmp(out, "alex") == 0);
    assert(copy_text("oversized", out, sizeof(out)) == -1 && out[0] == '\0');
    assert(copy_text("", out, 1) == 0 && out[0] == '\0');
    assert(copy_text("x", out, 1) == -1);
    assert(copy_text("x", out, 0) == -1);
    assert(copy_text(NULL, out, sizeof(out)) == -1);
    assert(copy_text("x", NULL, 8) == -1);
    puts("bounded_copy: exact fit, truncation, terminator and null cases passed");
    return 0;
}
""",
    },
    "format_message": {
        "title": "Untrusted format strings", "cwe": "CWE-134", "difficulty": "Intermediate",
        "summary": "The input is used as the snprintf format, so percent sequences are interpreted as formatting instructions.",
        "repair_explanation": "Use a constant %s format and pass input as data. Check the return value and report truncation instead of claiming success.",
        "objective": "Format arbitrary user text as literal text in a bounded C buffer.",
        "target_filename": "format_message.c", "test_filename": "test_format_message.c",
        "initial_vulnerable_code": """int format_message(const char *input, char *out, size_t capacity) {
    int written = snprintf(out, capacity, input);
    return written < 0 ? -1 : 0;
}
""",
        "repaired_secure_code": r"""int format_message(const char *input, char *out, size_t capacity) {
    if (input == NULL || out == NULL || capacity == 0) return -1;
    int written = snprintf(out, capacity, "%s", input);
    if (written < 0 || (size_t)written >= capacity) {
        out[0] = '\0';
        return -1;
    }
    return 0;
}
""",
        "c_test": r"""int main(void) {
    char out[64];
    assert(format_message("hello", out, sizeof(out)) == 0 && strcmp(out, "hello") == 0);
    assert(format_message("too long", out, 3) == -1);
    assert(format_message("%s %n %%", out, sizeof(out)) == 0);
    assert(strcmp(out, "%s %n %%") == 0);
    assert(format_message("", out, 1) == 0 && out[0] == '\0');
    assert(format_message(NULL, out, sizeof(out)) == -1);
    assert(format_message("x", NULL, 8) == -1);
    assert(format_message("x", out, 0) == -1);
    puts("format_message: literal percent text, truncation, empty and null cases passed");
    return 0;
}
""",
    },
    "parse_count": {
        "title": "Unchecked numeric input", "cwe": "CWE-20", "difficulty": "Intermediate",
        "summary": "atoi cannot report invalid text or overflow, and this parser accepts every input as a valid count.",
        "repair_explanation": "Accept nonempty ASCII digits only, accumulate with an INT_MAX guard, and reject malformed or out-of-range counts. Whitespace and signs are intentionally unsupported.",
        "objective": "Parse nonnegative decimal counts in C with explicit validation and range checks.",
        "target_filename": "parse_count.c", "test_filename": "test_parse_count.c",
        "initial_vulnerable_code": """int parse_count(const char *text, int *out) {
    *out = atoi(text);
    return 0;
}
""",
        "repaired_secure_code": r"""int parse_count(const char *text, int *out) {
    int value = 0;
    if (text == NULL || out == NULL || text[0] == '\0') return -1;
    for (size_t i = 0; text[i] != '\0'; ++i) {
        if (text[i] < '0' || text[i] > '9') return -1;
        int digit = text[i] - '0';
        if (value > (INT_MAX - digit) / 10) return -1;
        value = value * 10 + digit;
    }
    *out = value;
    return 0;
}
""",
        "c_test": """int main(void) {
    int out = -1;
    char maximum[64];
    assert(parse_count("123", &out) == 0 && out == 123);
    assert(parse_count("12x", &out) == -1 && out == 123);
    assert(parse_count("0", &out) == 0 && out == 0);
    assert(parse_count("0007", &out) == 0 && out == 7);
    assert(parse_count("", &out) == -1);
    assert(parse_count("-1", &out) == -1);
    assert(parse_count(" 1", &out) == -1);
    assert(parse_count("999999999999999999999999999999", &out) == -1);
    snprintf(maximum, sizeof(maximum), "%d", INT_MAX);
    assert(parse_count(maximum, &out) == 0 && out == INT_MAX);
    assert(parse_count(NULL, &out) == -1);
    assert(parse_count("1", NULL) == -1);
    puts("parse_count: valid digits, malformed input, limits and null cases passed");
    return 0;
}
""",
    },
    "packet_copy": {
        "title": "Packet copy without capacity checks", "cwe": "CWE-787", "difficulty": "Beginner",
        "summary": "memcpy copies the requested packet length while ignoring the destination capacity.",
        "repair_explanation": "Validate the pointers and reject length greater than capacity before copying. Input must contain length readable bytes and must not overlap output.",
        "objective": "Copy a C packet payload only when it fits in the supplied destination capacity.",
        "target_filename": "packet_copy.c", "test_filename": "test_packet_copy.c",
        "initial_vulnerable_code": """int copy_packet(unsigned char *out, size_t capacity, const unsigned char *input, size_t length) {
    memcpy(out, input, length);
    return 0;
}
""",
        "repaired_secure_code": """int copy_packet(unsigned char *out, size_t capacity, const unsigned char *input, size_t length) {
    if (out == NULL || input == NULL || length > capacity) return -1;
    memcpy(out, input, length);
    return 0;
}
""",
        "c_test": """int main(void) {
    unsigned char out[4] = {9, 9, 9, 9};
    const unsigned char input[4] = {1, 2, 3, 4};
    assert(copy_packet(out, 2, input, 2) == 0 && out[0] == 1 && out[1] == 2);
    assert(copy_packet(out, 3, input, 4) == -1 && out[3] == 9);
    assert(copy_packet(out, 4, input, 4) == 0 && memcmp(out, input, 4) == 0);
    assert(copy_packet(out, 0, input, 0) == 0);
    assert(copy_packet(NULL, 4, input, 1) == -1);
    assert(copy_packet(out, 4, NULL, 1) == -1);
    puts("packet_copy: exact bounds, oversized payload, zero length and null cases passed");
    return 0;
}
""",
    },
}
