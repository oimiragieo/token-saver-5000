# Using Token Saver 5000 in a product

You can run Token Saver 5000 for personal use or inside your company, including in production, without paying a license fee or registering for a key. The [Business Source License 1.1](LICENSE) governs this version. This guide explains the production grant and gives examples.

## Does my use need a commercial agreement?

| What you do | Terms for this version |
| --- | --- |
| Evaluate, test, modify or fork the code | Permitted under BUSL. Keep the license and applicable notices with copies. |
| Run a private MCP server for employees or contractors working on your behalf | Included in the production grant. |
| Sell a support assistant that compresses tickets behind the scenes and returns answers | Included. Your customers use the assistant and receive its output. |
| Write an independent editor integration that connects to a server the user supplies | The client can use the protocol without a license for this code. The server's terms still apply to its operator. |
| Operate a hosted compression API or managed MCP endpoint for outside users | Get a commercial agreement before production use, even for a free tier. |
| Embed the engine in an IDE or SDK so customers can compress their own context as a feature | Get a commercial agreement for that production offering, even when bundled or rebranded. |
| Distribute copies or a modified fork under BUSL | Permitted. Display the full license with each copy. The production grant applies when someone runs it in production. |
| Ship the code under different terms or with additional contractual guarantees | Requires a separate agreement. See [Contact](#contact). |

The distinction is what your customers can do. A paid application can use the engine internally. If you use this code or a modified version in production to give third parties access to **all or a substantial part** of its context compression or selective retrieval functionality as a feature, you need separate permission. The price and branding of the offering do not change that test.

## Copies and attribution

Keep [LICENSE](LICENSE) conspicuous and retain the applicable [notices](NOTICE) in source and binary distributions. Modifying or renaming the software leaves these obligations in place. The license does not grant branding rights or imply endorsement. Independently written software that uses the same ideas or public protocols without using this code is outside this grant.

## Which version do I have?

- The [PyPI 0.11.0 release](https://pypi.org/project/gotcontext-server/0.11.0/) and the [last MIT snapshot](https://github.com/oimiragieo/token-saver-5000/tree/mit-final) retain their MIT terms.
- Some later source snapshots still reported `0.11.0` after the [June 2026 license change](https://github.com/oimiragieo/token-saver-5000/commit/673877da00cf86b6238b63a4a89bce220c19bc3e). Check the license that came with your copy. The earlier BUSL grant and its June 18, 2030 cutoff remain in effect for those versions, subject to the earlier date rule in that license.
- For `0.12.0` and subsequent versions carrying this grant, each version converts to [Apache 2.0](https://www.apache.org/licenses/LICENSE-2.0) four years after its first public distribution under BUSL. Repackaging or downloading that version later does not restart the clock.

## Contact

For an embedded product, hosted offering, custom terms, or support, [contact gotcontext.ai](https://gotcontext.ai/pricing). Include the version, who runs the server, and which functions customers can access. Hosted plans and support are separate from the free rights granted by the source license.
