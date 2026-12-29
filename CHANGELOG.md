# Changelog

## 0.2.1

- Published from GitHub with npm trusted publishing. No code change.

## 0.2.0

- One label per person across the model calls of a conversation, through the SDK conversation. The `_rN`
  renaming (`[PERSON_1_r2]`) is gone.
- A conversation is the `thread_id` of the run (`thread_id:<id>`); `conversationKey` names another key or a
  function. No id: a fresh table for that call only; `sharedConversation: true` opts in to one shared table.
- `labels(id)`, `loadLabels(labels, id)`, `forget(id)`; `labelsInState: true` keeps the table in the graph state
  (off by default; it writes real values into the checkpoint store), also for runs with no id.
- One promise queue per conversation, a bounded store (`maxConversations`, never evicting a conversation in use),
  bounded masked-text memory per conversation, label tables capped at the API's limits (a table over the cap fails
  the call before the model call), loaded tables validated.
- Messages already masked in a conversation are not sent again.
- Needs `opami-protect` `^0.3.0`: `client.conversation()` first shipped in the npm SDK 0.3.0 (0.2.x has none).
  `zod` is now a runtime dependency. `labels` is now a refused option.
