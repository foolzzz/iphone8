#ifndef IPHONE8_MACOS_BRIDGE_H
#define IPHONE8_MACOS_BRIDGE_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

typedef void (*ip8_frame_handler)(void *context, const uint32_t *pixels,
                                  uint32_t width, uint32_t height, uint64_t executed);

int32_t ip8_self_test(void);
bool ip8_persona_json(const char *firmware_root, char *out, size_t capacity);
bool ip8_session_open(const char *guest_binary, const char *firmware_root,
                      const char *data_root, char *error, size_t error_cap);
bool ip8_session_open_ex(const char *guest_binary, const char *firmware_root,
                         const char *data_root, bool start_unlocked,
                         char *error, size_t error_cap);
int32_t ip8_session_step(uint64_t budget, ip8_frame_handler callback, void *context,
                         char *error, size_t error_cap);
bool ip8_session_take_launch_request(char *out, size_t capacity);
void ip8_session_touch(uint32_t phase, float x, float y);
void ip8_session_home(void);
void ip8_session_set_battery(int32_t percent);
void ip8_session_close(void);
bool ip8_jit_is_active(void);
uint64_t ip8_session_jit_blocks(void);
uint64_t ip8_session_jit_retired(void);
bool ip8_probe_stock_binary(const char *firmware_root, const char *data_root,
                            const char *guest_binary_path, uint64_t budget,
                            char *out, size_t capacity);

#endif
