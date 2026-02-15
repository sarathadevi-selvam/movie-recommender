
def collection_exists(client, name: str) -> bool:
    return any(c.name == name for c in client.list_collections())
