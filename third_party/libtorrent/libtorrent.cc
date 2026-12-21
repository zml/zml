#include "libtorrent.h"

#include <cstdio>
#include <cstring>
#include <limits>
#include <memory>
#include <stdexcept>
#include <utility>
#include <vector>

#include <libtorrent/alert_types.hpp>
#include <libtorrent/load_torrent.hpp>
#include <libtorrent/magnet_uri.hpp>
#include <libtorrent/session.hpp>
#include <libtorrent/torrent_info.hpp>
#include <libtorrent/torrent_status.hpp>
#include <libtorrent/version.hpp>

namespace lt = libtorrent;

struct lt_session {
    lt::session value;
};

struct lt_torrent {
    lt::torrent_handle value;
};

namespace {

void set_error(lt_error* error, const char* message) {
    if (error != nullptr) {
        std::snprintf(error->message, sizeof(error->message), "%s", message);
    }
}

template <typename Function>
lt_result guard(lt_error* error, Function&& function) {
    set_error(error, "");
    try {
        return function();
    } catch (const std::exception& exception) {
        set_error(error, exception.what());
    } catch (...) {
        set_error(error, "unknown libtorrent error");
    }
    return LT_ERROR;
}

template <typename Type>
Type& require(Type* pointer) {
    if (pointer == nullptr) {
        throw std::invalid_argument("null argument");
    }
    return *pointer;
}

lt_result add_torrent(lt_session* session, lt::add_torrent_params params, const char* save_path, bool download_all, lt_torrent** out) {
    params.save_path = &require(save_path);
    params.flags &= ~(lt::torrent_flags::paused | lt::torrent_flags::auto_managed);
    params.flags |= lt::torrent_flags::duplicate_is_error;
    if (!download_all) {
        params.file_priorities.clear();
        params.flags |= lt::torrent_flags::default_dont_download;
    }
    auto torrent = std::make_unique<lt_torrent>();
    torrent->value = require(session).value.add_torrent(std::move(params));
    *out = torrent.release();
    return LT_OK;
}

void copy_info_hashes(const lt::info_hash_t& hashes, lt_info_hashes* out) {
    require(out) = {};
    if (hashes.has_v1()) std::memcpy(out->v1, hashes.v1.data(), sizeof(out->v1));
    if (hashes.has_v2()) std::memcpy(out->v2, hashes.v2.data(), sizeof(out->v2));
}

template <typename Function>
lt_result with_piece(const lt_torrent* torrent, int32_t index, lt_error* error, Function&& function) {
    return guard(error, [&] {
        auto const& handle = require(torrent).value;
        auto info = handle.torrent_file();
        if (!info) return LT_NOT_READY;
        if (index < 0 || index >= info->num_pieces()) throw std::out_of_range("piece index");
        function(handle, lt::piece_index_t{index});
        return LT_OK;
    });
}

}

const char* lt_version(void) {
    return lt::version();
}

lt_result lt_session_create(const char* listen_interfaces, lt_session** out, lt_error* error) {
    return guard(error, [&] {
        require(out) = nullptr;
        lt::settings_pack settings;
        if (listen_interfaces != nullptr) settings.set_str(lt::settings_pack::listen_interfaces, listen_interfaces);
        settings.set_bool(lt::settings_pack::close_redundant_connections, false);
        settings.set_int(lt::settings_pack::min_reconnect_time, 5);
        auto mask = lt::alert_category::error | lt::alert_category::storage;
        settings.set_int(lt::settings_pack::alert_mask, static_cast<int>(static_cast<uint32_t>(mask)));
        *out = new lt_session{lt::session{lt::session_params{std::move(settings)}}};
        return LT_OK;
    });
}

void lt_session_destroy(lt_session* session) {
    delete session;
}

lt_result lt_session_listen_port(lt_session* session, uint16_t* out, lt_error* error) {
    return guard(error, [&] {
        require(out) = require(session).value.listen_port();
        return LT_OK;
    });
}

lt_result lt_session_add_magnet(lt_session* session, const char* magnet, const char* save_path, bool download_all,
                                lt_torrent** out, lt_error* error) {
    return guard(error, [&] {
        require(out) = nullptr;
        return add_torrent(session, lt::parse_magnet_uri(&require(magnet)), save_path, download_all, out);
    });
}

lt_result lt_session_add_metainfo(lt_session* session, const void* data, size_t size, const char* save_path, bool download_all,
                                  lt_torrent** out, lt_error* error) {
    return guard(error, [&] {
        require(out) = nullptr;
        if (data == nullptr || size > static_cast<size_t>(std::numeric_limits<std::ptrdiff_t>::max())) {
            throw std::invalid_argument("invalid metainfo buffer");
        }
        return add_torrent(session, lt::load_torrent_buffer({static_cast<const char*>(data), static_cast<std::ptrdiff_t>(size)}),
                           save_path, download_all, out);
    });
}

lt_result lt_session_remove(lt_session* session, lt_torrent* torrent, bool delete_files, lt_error* error) {
    return guard(error, [&] {
        require(session).value.remove_torrent(require(torrent).value, delete_files ? lt::session::delete_files : lt::remove_flags_t{});
        return LT_OK;
    });
}

void lt_torrent_destroy(lt_torrent* torrent) {
    delete torrent;
}

uint32_t lt_torrent_id(const lt_torrent* torrent) {
    return torrent == nullptr ? 0 : torrent->value.id();
}

lt_result lt_magnet_info_hashes(const char* magnet, lt_info_hashes* out, lt_error* error) {
    return guard(error, [&] {
        copy_info_hashes(lt::parse_magnet_uri(&require(magnet)).info_hashes, out);
        return LT_OK;
    });
}

lt_result lt_torrent_info_hashes(const lt_torrent* torrent, lt_info_hashes* out, lt_error* error) {
    return guard(error, [&] {
        copy_info_hashes(require(torrent).value.info_hashes(), out);
        return LT_OK;
    });
}

lt_result lt_torrent_status(const lt_torrent* torrent, lt_status* out, lt_error* error) {
    return guard(error, [&] {
        auto status = require(torrent).value.status(lt::status_flags_t{});
        require(out) = {status.has_metadata, status.is_seeding, status.total_wanted, status.total_wanted_done, {}};
        if (status.errc) set_error(&out->error, status.errc.message().c_str());
        return LT_OK;
    });
}

lt_result lt_torrent_metadata(const lt_torrent* torrent, lt_metadata* out, lt_error* error) {
    return guard(error, [&] {
        auto info = require(torrent).value.torrent_file();
        if (!info) return LT_NOT_READY;
        require(out) = {info->layout().num_files(), info->num_pieces(), info->piece_length()};
        return LT_OK;
    });
}

lt_result lt_torrent_file(const lt_torrent* torrent, int32_t index, lt_file_info* out,
                          char* path, size_t path_capacity, size_t* path_size, lt_error* error) {
    return guard(error, [&] {
        auto info = require(torrent).value.torrent_file();
        if (!info) return LT_NOT_READY;
        auto const& files = info->layout();
        if (index < 0 || index >= files.num_files()) throw std::out_of_range("file index");
        auto file = lt::file_index_t{index};
        require(out) = {files.file_size(file), files.file_offset(file), files.pad_file_at(file)};
        auto name = files.file_path(file);
        require(path_size) = name.size() + 1;
        if (path == nullptr || path_capacity < *path_size) return LT_BUFFER_TOO_SMALL;
        std::memcpy(path, name.c_str(), *path_size);
        return LT_OK;
    });
}

lt_result lt_torrent_set_file_priority(const lt_torrent* torrent, int32_t index, uint8_t priority, lt_error* error) {
    return guard(error, [&] {
        auto const& handle = require(torrent).value;
        auto info = handle.torrent_file();
        if (!info) return LT_NOT_READY;
        if (index < 0 || index >= info->layout().num_files() || priority > 7) throw std::invalid_argument("file index or priority");
        handle.file_priority(lt::file_index_t{index}, lt::download_priority_t{priority});
        return LT_OK;
    });
}

lt_result lt_torrent_set_piece_priority(const lt_torrent* torrent, int32_t index, uint8_t priority, lt_error* error) {
    return with_piece(torrent, index, error, [&](auto const& handle, auto piece) {
        if (priority > 7) throw std::invalid_argument("piece priority");
        handle.piece_priority(piece, lt::download_priority_t{priority});
    });
}

lt_result lt_torrent_have_piece(const lt_torrent* torrent, int32_t index, bool* out, lt_error* error) {
    return with_piece(torrent, index, error, [&](auto const& handle, auto piece) {
        require(out) = handle.have_piece(piece);
    });
}

lt_result lt_torrent_request_piece(const lt_torrent* torrent, int32_t index, int32_t deadline_ms, lt_error* error) {
    return with_piece(torrent, index, error, [&](auto const& handle, auto piece) {
        if (deadline_ms < 0) throw std::invalid_argument("negative deadline");
        handle.set_piece_deadline(piece, deadline_ms, lt::torrent_handle::alert_when_available);
    });
}

lt_result lt_torrent_reset_piece_deadline(const lt_torrent* torrent, int32_t index, lt_error* error) {
    return with_piece(torrent, index, error, [&](auto const& handle, auto piece) {
        handle.reset_piece_deadline(piece);
    });
}

lt_result lt_session_poll(lt_session* session, lt_piece_callback callback, void* context, lt_error* error) {
    return guard(error, [&] {
        if (callback == nullptr) throw std::invalid_argument("null callback");
        std::vector<lt::alert*> alerts;
        require(session).value.pop_alerts(&alerts);
        for (auto alert : alerts) {
            auto piece = lt::alert_cast<lt::read_piece_alert>(alert);
            if (piece == nullptr) continue;
            lt_piece_event event{piece->handle.id(), static_cast<int32_t>(piece->piece), nullptr, 0, {}};
            if (piece->error) {
                set_error(&event.error, piece->error.message().c_str());
            } else {
                event.data = piece->buffer.get();
                event.size = static_cast<size_t>(piece->size);
            }
            callback(context, &event);
        }
        return LT_OK;
    });
}
