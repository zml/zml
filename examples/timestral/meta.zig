const std = @import("std");

/// Builds a `Subset` by copying, field by field, the matching fields of `config`
/// (a struct value, or a single-item pointer to one).
/// A `snake_case` field missing from `config` is taken from a `snakeCase(self)` method if one exists,
/// otherwise from its default value; if neither exists, it's a compile error.
pub fn shallowPick(config: anytype, comptime Subset: type) Subset {
    const Config = switch (@typeInfo(@TypeOf(config))) {
        .pointer => |p| blk: {
            if (p.size != .one) {
                @compileError(
                    "pick: expected a struct or a single-item pointer to one, got " ++ @typeName(@TypeOf(config)),
                );
            }
            break :blk p.child;
        },
        else => @TypeOf(config),
    };

    const info = @typeInfo(Subset).@"struct";
    var result: Subset = undefined;
    inline for (info.field_names, info.field_types, info.field_attrs) |name, Field, attrs| {
        const method = comptime snakeToCamel(name);
        if (@hasField(Config, name)) {
            @field(result, name) = @field(config, name);
        } else if (comptime hasSelfOnlyMethod(Config, method)) {
            const value: Config = if (Config == @TypeOf(config)) config else config.*;
            @field(result, name) = @field(Config, method)(value);
        } else if (attrs.defaultValue(Field)) |default| {
            @field(result, name) = default;
        } else {
            @compileError("pick: field '" ++ name ++ "' of " ++ @typeName(Subset) ++
                " not found in " ++ @typeName(Config) ++ " and has no default value");
        }
    }
    return result;
}

/// True if `T` declares a function `name` whose only parameter is `self`.
fn hasSelfOnlyMethod(comptime T: type, comptime name: []const u8) bool {
    if (!@hasDecl(T, name)) return false;
    return switch (@typeInfo(@TypeOf(@field(T, name)))) {
        .@"fn" => |f| f.param_types.len == 1,
        else => false,
    };
}

fn snakeToCamel(comptime s: []const u8) []const u8 {
    comptime {
        var buf: [s.len]u8 = undefined;
        var n: usize = 0;
        var upper = false;
        for (s) |c| {
            if (c == '_') {
                upper = true;
                continue;
            }
            buf[n] = if (upper) std.ascii.toUpper(c) else c;
            upper = false;
            n += 1;
        }
        const out = buf[0..n].*;
        return &out;
    }
}

