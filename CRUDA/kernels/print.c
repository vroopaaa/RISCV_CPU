// print.c -- nn_print / nn_printf: text out through the emulator's console
// address (docs/design/console.md). Host code only.
//
// The programs are built -nostdlib, so there is no C library and no libgcc:
// everything here is plain loops, and 64-bit numbers are turned into decimal
// digits by div10() below instead of a 64-bit divide (which would need
// libgcc's __udivdi3).
#include <stdarg.h>
#include <stdint.h>
#include "nn.h"

void nn_print(const char* s) {
    while (*s != '\0') {
        nn_putc(*s);
        s++;
    }
}

static void put_repeat(char c, uint32_t n) {
    for (uint32_t i = 0; i < n; i++)
        nn_putc(c);
}

// *v = *v / 10; returns *v % 10. Long division 16 bits at a time, so every
// step is a 32-bit divide: (remainder < 10) * 2^16 + 16 bits < 10 * 2^16.
static uint32_t div10(uint64_t* v) {
    uint64_t q = 0;
    uint32_t r = 0;
    for (int s = 48; s >= 0; s -= 16) {
        uint32_t cur = (r << 16) | (uint32_t)((*v >> s) & 0xFFFFu);
        q = (q << 16) | (cur / 10u);
        r = cur % 10u;
    }
    *v = q;
    return r;
}

// Prints mag in base 10 or 16, with a '-' in front if negative, padded to
// width: spaces on the right if left, else zeros after the sign if zero,
// else spaces on the left.
static void put_number(uint64_t mag, int negative, uint32_t base, int upper,
                       uint32_t width, int left, int zero) {
    char digits[20];                    // 2^64 - 1 has 20 decimal digits
    uint32_t n = 0;
    do {
        uint32_t d;
        if (base == 16u) {
            d = (uint32_t)(mag & 0xFu);
            mag >>= 4;
        } else {
            d = div10(&mag);
        }
        digits[n] = (char)(d < 10u ? '0' + d : (upper ? 'A' : 'a') + (d - 10u));
        n++;
    } while (mag != 0);

    uint32_t len = n + (negative ? 1u : 0u);
    uint32_t pad = width > len ? width - len : 0u;
    if (!left && !zero)
        put_repeat(' ', pad);
    if (negative)
        nn_putc('-');
    if (!left && zero)
        put_repeat('0', pad);
    while (n > 0) {
        n--;
        nn_putc(digits[n]);
    }
    if (left)
        put_repeat(' ', pad);
}

// Prints the n characters at s, padded to width with spaces (left or right).
static void put_text(const char* s, uint32_t n, uint32_t width, int left) {
    uint32_t pad = width > n ? width - n : 0u;
    if (!left)
        put_repeat(' ', pad);
    for (uint32_t i = 0; i < n; i++)
        nn_putc(s[i]);
    if (left)
        put_repeat(' ', pad);
}

void nn_printf(const char* fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    while (*fmt != '\0') {
        char c = *fmt;
        fmt++;
        if (c != '%') {
            nn_putc(c);
            continue;
        }

        // %[flags][width][l|ll]conversion
        int left = 0, zero = 0;
        while (*fmt == '-' || *fmt == '0') {
            if (*fmt == '-')
                left = 1;
            else
                zero = 1;
            fmt++;
        }
        uint32_t width = 0;
        while (*fmt >= '0' && *fmt <= '9') {
            width = width * 10u + (uint32_t)(*fmt - '0');
            fmt++;
        }
        uint32_t longs = 0;                 // 0: int, 1: long (32-bit here), 2: long long
        while (*fmt == 'l') {
            longs++;
            fmt++;
        }
        char conv = *fmt;
        if (conv == '\0') {                 // format ends inside a conversion
            nn_putc('%');
            break;
        }
        fmt++;

        if (conv == 'd' || conv == 'i') {
            int64_t v;
            if (longs >= 2)
                v = va_arg(ap, long long);
            else if (longs == 1)
                v = va_arg(ap, long);
            else
                v = va_arg(ap, int);
            uint64_t mag = v < 0 ? (uint64_t)0 - (uint64_t)v : (uint64_t)v;
            put_number(mag, v < 0, 10u, 0, width, left, zero);
        } else if (conv == 'u' || conv == 'x' || conv == 'X') {
            uint64_t v;
            if (longs >= 2)
                v = va_arg(ap, unsigned long long);
            else if (longs == 1)
                v = va_arg(ap, unsigned long);
            else
                v = va_arg(ap, unsigned int);
            put_number(v, 0, conv == 'u' ? 10u : 16u, conv == 'X', width, left, zero);
        } else if (conv == 'c') {
            char ch = (char)va_arg(ap, int);
            put_text(&ch, 1u, width, left);
        } else if (conv == 's') {
            const char* s = va_arg(ap, const char*);
            uint32_t n = 0;
            while (s[n] != '\0')
                n++;
            put_text(s, n, width, left);
        } else if (conv == '%') {
            nn_putc('%');
        } else {                            // not supported: print it as written
            nn_putc('%');
            nn_putc(conv);
        }
    }
    va_end(ap);
}
