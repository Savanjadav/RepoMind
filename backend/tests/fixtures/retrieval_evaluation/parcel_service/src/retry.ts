export class RetryPolicy {
  maxAttempts = 3;
}

export function shouldRetry(attempt: number, maxAttempts: number): boolean {
  return attempt < maxAttempts;
}
