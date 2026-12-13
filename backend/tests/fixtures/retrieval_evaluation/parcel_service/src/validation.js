export function validateItems(items) {
  if (!Array.isArray(items) || items.length === 0 || items.length > 20) {
    throw new Error("expected between 1 and 20 items");
  }
  for (const item of items) {
    if (!Number.isInteger(item.quantity) || item.quantity < 1 ||
        !Number.isInteger(item.priceCents) || item.priceCents < 0) {
      throw new Error("invalid quantity or price");
    }
  }
}
