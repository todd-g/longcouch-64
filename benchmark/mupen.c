// Minimal standalone frontend. No external plugins or persistent settings.
#include <dlfcn.h>
#include <stdio.h>
#include <stdlib.h>
#include "m64p_frontend.h"
#include "m64p_config.h"
#include "main/version.h"

static void log_core(void *ctx, int level, const char *message) {
    (void)ctx;
    if (level <= M64MSG_ERROR) fprintf(stderr, "%s\n", message);
}
#define CHECK(cmd) do { m64p_error rc = (cmd); if (rc) { \
    fprintf(stderr, "%s failed (%d)\n", #cmd, rc); exit(1); } } while (0)
#define LOAD(name) ptr_##name name = (ptr_##name)dlsym(lib, #name); if (!name) return 1

int main(int argc, char **argv) {
    if (argc != 5) return 1;
    void *lib = dlopen(argv[1], RTLD_NOW | RTLD_LOCAL);
    if (!lib) { fprintf(stderr, "%s\n", dlerror()); return 1; }
    LOAD(CoreStartup);
    LOAD(CoreDoCommand);
    LOAD(ConfigOpenSection);
    LOAD(ConfigSetParameter);
    CHECK(CoreStartup(FRONTEND_API_VERSION, argv[3], argv[4], NULL, log_core, NULL, NULL));
    m64p_handle section;
    CHECK(ConfigOpenSection("Core", &section));
    int mode = 1;
    CHECK(ConfigSetParameter(section, "R4300Emulator", M64TYPE_INT, &mode));
    static unsigned char rom[4096 + (1 << 20)];
    FILE *in = fopen(argv[2], "rb");
    if (!in || fread(rom, 1, sizeof(rom), in) != sizeof(rom)) return 1;
    fclose(in);
    CHECK(CoreDoCommand(M64CMD_ROM_OPEN, sizeof(rom), rom));
    CHECK(CoreDoCommand(M64CMD_EXECUTE, 0, NULL));
    return 1; // successful trials terminate inside bench_tick
}
