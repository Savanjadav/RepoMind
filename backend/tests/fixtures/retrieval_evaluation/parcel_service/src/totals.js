export function calculateTotal(items) {
  return items.reduce((total, item) => total + item.quantity * item.priceCents, 0);
}
