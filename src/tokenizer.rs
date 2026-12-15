//! BPE tokenizer, re-exported from `fixstate_infer`.
//!
//! The implementation now lives in the sibling `fixstate-infer` crate
//! (its CPU inference snapshot vendors `tokenizer.rs` alongside the
//! model), so it is single-sourced there rather than duplicated here.
//! Re-exporting keeps the original path working:
//! `fixstate_bot::tokenizer::BpeTokenizer`, the name the agent sources
//! import (`encode`, `decode`, `decode_concat`, `from_file`,
//! `from_json_str` — HF `tokenizers` JSON format, whitespace
//! pre-tokenizer, unknown chars -> `<unk>`).

pub use fixstate_infer::tokenizer::BpeTokenizer;

#[cfg(test)]
mod tests {
    use super::*;

    // Self-contained stand-in for the original external-fixture test,
    // which depended on `../data/tokenizer_8192.json` in the hlg tree.
    #[test]
    fn bpe_roundtrip_inline() {
        let json = r#"{"model":{"vocab":{"<unk>":0,"h":1,"i":2,"hi":3,"Ġyo":4},"merges":[["h","i"]],"unk_token":"<unk>"}}"#;
        let tok = BpeTokenizer::from_json_str(json).unwrap();
        // "hi" merges to the single "hi" piece (id 3)
        assert_eq!(tok.encode("hi"), vec![3]);
        // whitespace split + unknown chars fall back to <unk> (id 0)
        assert_eq!(tok.encode("hi zz"), vec![3, 0, 0]);
        assert_eq!(tok.decode_concat(&[3]), "hi");
        // decode joins with spaces and maps Ġ back to a space
        assert_eq!(tok.decode(&[4]), " yo ");
    }
}
