import tiktoken

enc = tiktoken.get_encoding("cl100k_base")

text = "retraction zorbulation flufenamic Shloosh acetylsalicylic"
tokens = enc.encode(text)
print(f"Characters : {len(text)}")
print(f"Tokens     : {len(tokens)}")
print(f"Decoded    : {[enc.decode([t]) for t in tokens]}")