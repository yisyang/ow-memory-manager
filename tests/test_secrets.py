from owm.secrets import redact


def test_redacts_common_credentials():
    text = ("key AKIAABCDEFGHIJKLMNOP and ghp_" + "a" * 36 + " and sk-" + "b" * 32 +
            " password=hunter2hunter2 and token: 'abcdefgh123'")
    out, n = redact(text)
    assert n == 5
    for secret in ("AKIAABCDEFGHIJKLMNOP", "ghp_", "sk-bbb", "hunter2", "abcdefgh123"):
        assert secret not in out
    assert "password=[redacted]" in out


def test_leaves_ordinary_text():
    text = "Rounding happens before tax; the token bucket refills every 5 s."
    assert redact(text) == (text, 0)


def test_private_key_block():
    out, n = redact("-----BEGIN RSA PRIVATE KEY-----\nMIIabc\n-----END RSA PRIVATE KEY-----\nrest")
    assert n == 1 and "MIIabc" not in out and out.endswith("rest")
