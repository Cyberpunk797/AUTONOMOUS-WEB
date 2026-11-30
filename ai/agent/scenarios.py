"""C teaching problem catalog with reference repairs and executable acceptance tests.

Stored repairs are demonstration fixtures, not generated solutions to arbitrary tasks.
The graph imports this catalog; C execution belongs to tools.py.
"""

TASK_SCENARIOS = {
    "auth_query": {
        "objective": "Build a bounded C authentication query formatter that rejects unsupported username characters.",
        "target_filename": "auth_query.c", "test_filename": "test_auth_query.c",
        "initial_vulnerable_code": '''int format_auth_query(const char *name, char *out) {
    char username[32];
    strcpy(username, name);
    sprintf(out, "SELECT id FROM users WHERE user='%s'", username);
    return 0;
}
''',
        "repaired_secure_code": r'''/* Demo policy: ASCII letters, digits and underscore; 1..31 bytes.
   Real database integrations should bind values with prepared statements. */
int format_auth_query(const char *name, char *out, size_t capacity) {
    const char prefix[] = "SELECT id FROM users WHERE user='";
    size_t length = 0;
    if (name == NULL || out == NULL || capacity == 0) return -1;
    out[0] = '\0';
    while (name[length] != '\0') {
        unsigned char ch = (unsigned char)name[length];
        if (length >= 31 || !((ch >= 'a' && ch <= 'z') ||
            (ch >= 'A' && ch <= 'Z') || (ch >= '0' && ch <= '9') || ch == '_')) return -1;
        ++length;
    }
    if (length == 0 || capacity < sizeof(prefix) + length + 1) return -1;
    memcpy(out, prefix, sizeof(prefix) - 1);
    memcpy(out + sizeof(prefix) - 1, name, length);
    out[sizeof(prefix) - 1 + length] = '\'';
    out[sizeof(prefix) + length] = '\0';
    return 0;
}
''',
        "c_test": r'''int main(void) {
    char out[128];
    const char expected[] = "SELECT id FROM users WHERE user='alice_01'";
    assert(format_auth_query("alice_01", out, sizeof(out)) == 0);
    assert(strcmp(out, expected) == 0);
    assert(format_auth_query("admin' OR '1'='1", out, sizeof(out)) == -1);
    assert(format_auth_query("", out, sizeof(out)) == -1);
    assert(format_auth_query("abcdefghijklmnopqrstuvwxyz123456", out, sizeof(out)) == -1);
    assert(format_auth_query(NULL, out, sizeof(out)) == -1);
    assert(format_auth_query("alice", NULL, 10) == -1);
    assert(format_auth_query("alice", out, 0) == -1);
    assert(format_auth_query("alice_01", out, sizeof(expected) - 1) == -1);
    assert(format_auth_query("alice_01", out, sizeof(expected)) == 0);
    assert(strcmp(out, expected) == 0);
    puts("auth_query: normal, injection, length, null and exact-capacity cases passed");
    return 0;
}
''',
    },
    "packet_alloc": {
        "objective": "Implement a C packet allocator with size_t multiplication overflow protection.",
        "target_filename": "packet_alloc.c", "test_filename": "test_packet_alloc.c",
        "initial_vulnerable_code": '''void *allocate_packet_array(size_t count, size_t size, const void *src) {
    void *out = malloc(count * size);
    memcpy(out, src, count * size);
    return out;
}
''',
        "repaired_secure_code": r'''int allocate_packet_array(void **out, size_t count, size_t size) {
    if (out == NULL) return -1;
    *out = NULL;
    if (count == 0 || size == 0 || count > SIZE_MAX / size) return -1;
    void *buffer = calloc(count, size);
    if (buffer == NULL) return -1;
    *out = buffer;
    return 0;
}
''',
        "c_test": r'''int main(void) {
    void *buffer = NULL;
    assert(allocate_packet_array(&buffer, 4, sizeof(int)) == 0);
    assert(buffer != NULL);
    for (size_t i = 0; i < 4 * sizeof(int); ++i) assert(((unsigned char *)buffer)[i] == 0);
    free(buffer);
    buffer = (void *)1;
    assert(allocate_packet_array(&buffer, SIZE_MAX, 2) == -1);
    assert(buffer == NULL);
    assert(allocate_packet_array(&buffer, 0, 1) == -1);
    assert(allocate_packet_array(&buffer, 1, 0) == -1);
    assert(allocate_packet_array(NULL, 1, 1) == -1);
    puts("packet_alloc: allocation, zero initialization, overflow and invalid arguments passed");
    return 0;
}
''',
    },
    "device_session": {
        "objective": "Validate a C device session initializer's pointers and bounded device name.",
        "target_filename": "device_session.c", "test_filename": "test_device_session.c",
        "initial_vulnerable_code": '''int init_device_session(const char *name, int *handle) {
    char path[64];
    strcpy(path, name);
    *handle = 1;
    return 0;
}
''',
        "repaired_secure_code": r'''/* Demonstration handle only; this does not open an operating-system device. */
int init_device_session(const char *name, int *handle) {
    char path[64];
    if (handle == NULL) return -1;
    *handle = -1;
    if (name == NULL || name[0] == '\0') return -1;
    int written = snprintf(path, sizeof(path), "/dev/%s", name);
    if (written < 0 || (size_t)written >= sizeof(path)) return -1;
    *handle = 1;
    return 0;
}
''',
        "c_test": r'''int main(void) {
    int handle = 42;
    char long_name[80];
    memset(long_name, 'x', sizeof(long_name));
    long_name[sizeof(long_name) - 1] = '\0';
    assert(init_device_session("tty0", &handle) == 0 && handle == 1);
    assert(init_device_session(NULL, &handle) == -1 && handle == -1);
    assert(init_device_session("", &handle) == -1);
    assert(init_device_session("tty0", NULL) == -1);
    assert(init_device_session(long_name, &handle) == -1 && handle == -1);
    puts("device_session: normal, null, empty and oversized name cases passed");
    return 0;
}
''',
    },
}


# Keep additional examples separate from the original milestone fixtures.
from ai.agent.practice_problems import PRACTICE_PROBLEMS

TASK_SCENARIOS.update(PRACTICE_PROBLEMS)

_ORIGINAL_DETAILS = {
    "auth_query": ("Authentication query safety", "CWE-120 / CWE-89", "Intermediate",
                   "Unbounded string copying and SQL formatting accept unsafe authentication input.",
                   "Use a bounded 1-31 character ASCII username policy, reject injection characters, and check output capacity. Real database integrations should bind parameters."),
    "packet_alloc": ("Allocation size overflow", "CWE-190", "Intermediate",
                     "Unchecked count * size multiplication can allocate too little memory.",
                     "Check size_t multiplication with SIZE_MAX, reject zero dimensions, and handle allocation failures before using the result."),
    "device_session": ("Device name and pointer validation", "CWE-476 / CWE-120", "Beginner",
                       "The initializer copies an unbounded device name and writes through an unchecked handle pointer.",
                       "Validate pointers and names, reject truncated paths, and initialize failure outputs. The handle is a teaching placeholder, not an OS device."),
}
for _key, _details in _ORIGINAL_DETAILS.items():
    for _field, _value in zip(("title", "cwe", "difficulty", "summary", "repair_explanation"), _details):
        TASK_SCENARIOS[_key][_field] = _value
    TASK_SCENARIOS[_key]["api_changed"] = _key in {"auth_query", "packet_alloc"}
