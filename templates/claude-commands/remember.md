Add a statement to the dialogue memory.

1. Call `mcp__token-saver__afm_add_message` with `role` `user` and the statement as `content`.
2. Report the importance that the tool assigned: `CRITICAL`, `RELEVANT` or `TRIVIAL`. The server sets it from the text. An allergy, for example, is `CRITICAL`.
3. Explain that `mcp__token-saver__afm_build_context` selects stored messages for a question within a token budget and keeps critical messages in preference to others.

Statement: $ARGUMENTS
