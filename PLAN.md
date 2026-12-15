# fixstate-bot (Public) — model ile çalışan bot sistemi

FixState modeli üzerinde çalışan agent/bot sistemi: araç kullanımı
(tool calling), çalışma zamanı (runtime) katmanı.

## Kaynak haritası (hlg/rust içinden çıkarılacaklar)

- `src/bin/agent.rs` — bot giriş noktası
- `src/agent_runtime.rs` — agent çalışma zamanı
- `src/agent_tools.rs` — araç tanımları/gerçekleştirmeleri

## Bağımlılık stratejisi

Çıkarım katmanı için **fixstate-infer** kullanılır (git bağımlılığı, public
olduğu için herkes clone edebilir). Model çekirdeği bu repoda tekrarlanmaz.
İlk iş: agent dosyalarının `hlg-core-rs` train modüllerine bağımlılığını
yalnızca çıkarım API'sine indirgemek.
