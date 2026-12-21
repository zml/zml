#pragma once

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct lt_session lt_session;
typedef struct lt_torrent lt_torrent;

typedef enum lt_result {
    LT_OK = 0,
    LT_ERROR,
    LT_NOT_READY,
    LT_BUFFER_TOO_SMALL,
} lt_result;

typedef struct lt_error {
    char message[256];
} lt_error;

typedef struct lt_metadata {
    int32_t file_count;
    int32_t piece_count;
    int32_t piece_length;
} lt_metadata;

typedef struct lt_info_hashes {
    uint8_t v1[20];
    uint8_t v2[32];
} lt_info_hashes;

typedef struct lt_file_info {
    int64_t size;
    int64_t offset;
    bool pad_file;
} lt_file_info;

typedef struct lt_status {
    bool has_metadata;
    bool is_seeding;
    int64_t total_wanted;
    int64_t total_wanted_done;
    lt_error error;
} lt_status;

typedef struct lt_piece_event {
    uint32_t torrent_id;
    int32_t piece;
    const void* data;
    size_t size;
    lt_error error;
} lt_piece_event;

typedef void (*lt_piece_callback)(void* context, const lt_piece_event* event);

const char* lt_version(void);

lt_result lt_session_create(const char* listen_interfaces, lt_session** out, lt_error* error);
lt_result lt_session_listen_port(lt_session* session, uint16_t* out, lt_error* error);
void lt_session_destroy(lt_session* session);

lt_result lt_session_add_magnet(lt_session* session, const char* magnet, const char* save_path, bool download_all,
                                lt_torrent** out, lt_error* error);
lt_result lt_session_add_metainfo(lt_session* session, const void* data, size_t size, const char* save_path, bool download_all,
                                  lt_torrent** out, lt_error* error);
lt_result lt_session_remove(lt_session* session, lt_torrent* torrent, bool delete_files, lt_error* error);
void lt_torrent_destroy(lt_torrent* torrent);
uint32_t lt_torrent_id(const lt_torrent* torrent);
lt_result lt_magnet_info_hashes(const char* magnet, lt_info_hashes* out, lt_error* error);
lt_result lt_torrent_info_hashes(const lt_torrent* torrent, lt_info_hashes* out, lt_error* error);

lt_result lt_torrent_status(const lt_torrent* torrent, lt_status* out, lt_error* error);
lt_result lt_torrent_metadata(const lt_torrent* torrent, lt_metadata* out, lt_error* error);
lt_result lt_torrent_file(const lt_torrent* torrent, int32_t index, lt_file_info* out,
                          char* path, size_t path_capacity, size_t* path_size, lt_error* error);
lt_result lt_torrent_set_file_priority(const lt_torrent* torrent, int32_t index, uint8_t priority, lt_error* error);
lt_result lt_torrent_set_piece_priority(const lt_torrent* torrent, int32_t index, uint8_t priority, lt_error* error);
lt_result lt_torrent_have_piece(const lt_torrent* torrent, int32_t index, bool* out, lt_error* error);
lt_result lt_torrent_request_piece(const lt_torrent* torrent, int32_t index, int32_t deadline_ms, lt_error* error);
lt_result lt_torrent_reset_piece_deadline(const lt_torrent* torrent, int32_t index, lt_error* error);

lt_result lt_session_poll(lt_session* session, lt_piece_callback callback, void* context, lt_error* error);

#ifdef __cplusplus
}
#endif
