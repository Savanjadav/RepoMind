import { validateItems } from "./validation.js";
import { calculateTotal } from "./totals.js";

export function quoteParcel(items) {
  validateItems(items);
  return { currency: "USD", totalCents: calculateTotal(items) };
}
