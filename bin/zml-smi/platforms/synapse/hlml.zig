//! C ABI bindings for Intel Gaudi HLML (`libhlml.so`, `/usr/include/habanalabs/hlml.h`).
const std = @import("std");

pub const name_buf_len = 64;
pub const version_buf_len = 128;
pub const pci_domain_len = 9;
pub const pci_addr_len = pci_domain_len + 10;
pub const pci_link_info_len = 10;

pub const Handle = *opaque {};

pub const Return = enum(c_uint) {
    success = 0,
    error_uninitialized = 1,
    error_invalid_argument = 2,
    error_not_supported = 3,
    error_already_initialized = 5,
    error_not_found = 6,
    error_insufficient_size = 7,
    error_driver_not_loaded = 9,
    error_timeout = 10,
    error_aip_is_lost = 15,
    error_memory = 20,
    error_no_data = 21,
    error_unknown = 49,
    _,
};

pub const ClockType = enum(c_uint) {
    soc = 0,
    ic = 1,
    mme = 2,
    tpc = 3,
};

pub const TempSensor = enum(c_uint) {
    on_aip = 0,
    on_board = 1,
    other = 2,
    hbm = 3,
    vrm = 4,
    ctemp = 5,
};

pub const PcieUtilCounter = enum(c_uint) {
    tx_bytes = 0,
    rx_bytes = 1,
};

pub const Memory = extern struct {
    free: c_ulonglong,
    total: c_ulonglong,
    used: c_ulonglong,
};

pub const Utilization = extern struct {
    aip: c_uint,
    memory: c_uint,
};

pub const PciCap = extern struct {
    link_speed: [pci_link_info_len]u8,
    link_width: [pci_link_info_len]u8,
    link_max_speed: [pci_link_info_len]u8,
    link_max_width: [pci_link_info_len]u8,
};

pub const PciInfo = extern struct {
    bus: c_uint,
    bus_id: [pci_addr_len]u8,
    device: c_uint,
    domain: c_uint,
    pci_device_id: c_uint,
    caps: PciCap,
    pci_rev: c_uint,
    pci_subsys_id: c_uint,
};

pub const Api = struct {
    // Required core symbols
    hlml_init: *const fn () callconv(.c) Return,
    hlml_device_get_count: *const fn (*c_uint) callconv(.c) Return,
    hlml_device_get_handle_by_index: *const fn (c_uint, *Handle) callconv(.c) Return,
    hlml_device_get_name: *const fn (Handle, [*]u8, c_uint) callconv(.c) Return,
    hlml_device_get_memory_info: *const fn (Handle, *Memory) callconv(.c) Return,
    hlml_device_get_utilization_rates: *const fn (Handle, *Utilization) callconv(.c) Return,
    hlml_device_get_temperature: *const fn (Handle, TempSensor, *c_uint) callconv(.c) Return,
    hlml_device_get_power_usage: *const fn (Handle, *c_uint) callconv(.c) Return,
    hlml_device_get_power_management_limit: *const fn (Handle, *c_uint) callconv(.c) Return,
    hlml_device_get_clock_info: *const fn (Handle, ClockType, *c_uint) callconv(.c) Return,
    hlml_device_get_max_clock_info: *const fn (Handle, ClockType, *c_uint) callconv(.c) Return,

    // Optional symbols (may be absent on older driver versions)
    hlml_shutdown: ?*const fn () callconv(.c) Return,
    hlml_get_driver_version: ?*const fn ([*]u8, c_uint) callconv(.c) Return,
    hlml_device_get_module_id: ?*const fn (Handle, *c_uint) callconv(.c) Return,
    hlml_device_get_minor_number: ?*const fn (Handle, *c_uint) callconv(.c) Return,
    hlml_device_get_pci_info: ?*const fn (Handle, *PciInfo) callconv(.c) Return,
    hlml_device_get_pcie_throughput: ?*const fn (Handle, PcieUtilCounter, *c_uint) callconv(.c) Return,
    hlml_device_get_curr_pcie_link_generation: ?*const fn (Handle, *c_uint) callconv(.c) Return,
    hlml_device_get_curr_pcie_link_width: ?*const fn (Handle, *c_uint) callconv(.c) Return,
};

pub const Error = error{
    Uninitialized,
    InvalidArgument,
    NotSupported,
    AlreadyInitialized,
    NotFound,
    InsufficientSize,
    DriverNotLoaded,
    Timeout,
    AipIsLost,
    Memory,
    NoData,
    Unknown,
};

pub fn ok(status: Return) bool {
    return status == .success;
}

pub fn check(status: Return) Error!void {
    return switch (status) {
        .success => {},
        .error_uninitialized => error.Uninitialized,
        .error_invalid_argument => error.InvalidArgument,
        .error_not_supported => error.NotSupported,
        .error_already_initialized => error.AlreadyInitialized,
        .error_not_found => error.NotFound,
        .error_insufficient_size => error.InsufficientSize,
        .error_driver_not_loaded => error.DriverNotLoaded,
        .error_timeout => error.Timeout,
        .error_aip_is_lost => error.AipIsLost,
        .error_memory => error.Memory,
        .error_no_data => error.NoData,
        .error_unknown, _ => error.Unknown,
    };
}

test "HLML C ABI struct sizes match hlml.h" {
    try std.testing.expectEqual(@as(usize, 24), @sizeOf(Memory));
    try std.testing.expectEqual(@as(usize, 8), @sizeOf(Utilization));
    try std.testing.expectEqual(@as(usize, 40), @sizeOf(PciCap));
    try std.testing.expectEqual(@as(usize, 84), @sizeOf(PciInfo));
    try std.testing.expectEqual(@as(usize, 4), @offsetOf(PciInfo, "bus_id"));
    try std.testing.expectEqual(@as(usize, 24), @offsetOf(PciInfo, "device"));
    try std.testing.expectEqual(@as(usize, 36), @offsetOf(PciInfo, "caps"));
}

test "HLML return code mapping" {
    try check(.success);
    try std.testing.expectError(error.NotSupported, check(.error_not_supported));
    try std.testing.expectError(error.AipIsLost, check(.error_aip_is_lost));
    try std.testing.expectError(error.Unknown, check(@fromBackingInt(@as(c_uint, 999))));
}
