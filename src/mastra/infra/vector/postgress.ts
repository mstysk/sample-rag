import { google } from "@ai-sdk/google";
import { PgVector } from "@mastra/pg";
import { MDocument } from "@mastra/rag";
import { embedMany } from "ai";

class PostgresVectorStore {
  private chunksFromHtml = async (html: string) => {
    const doc = MDocument.fromHTML(html);
    return await doc.chunk();
  };

  upsertDocuments = async (html: string) => {
    const chunks = await this.chunksFromHtml(html);

    const pgVector = PostgresVectorStore1.getInstance();

    await pgVector.createIndex({
      indexName: "test_index",
      dimension: 1536,
    });

    const embeddings = await EmbeddingModel.embedMany(chunks);

    await pgVector.upsert({
      indexName: "test_index",
      vectors: embeddings,
      metadata: chunks?.map((chunk: any) => ({ text: chunk.text })),
    });
  };
}

class PostgresVectorStore1 {
  static instance: PgVector;
  static getInstance(): PgVector {
    if (this.instance) {
      return this.instance;
    }
    this.instance = new PgVector({
      connectionString: process.env.POSTGRESS_CONNECTION_STRING!,
    });
    return this.instance;
  }
}

class EmbeddingModel {
  async embedMany(chunks: Document<Metadata>[]) {
    return await embedMany({
      values: chunks.map((chunk) => chunk.text),
      model: google.textEmbeddingModel("gemini-embedding-001"),
    });
  }
}
