// Save as test.mjs and run: node test.mjs

import { BedrockRuntimeClient, InvokeModelCommand } from '@aws-sdk/client-bedrock-runtime'

const client = new BedrockRuntimeClient({})

const response = await client.send(
	new InvokeModelCommand({
		modelId: 'us.anthropic.claude-haiku-4-5-20251001-v1:0',
		contentType: 'application/json',
		body: JSON.stringify({
			anthropic_version: 'bedrock-2023-05-31',
			max_tokens: 512,
			messages: [{ role: 'user', content: 'In one sentence, what is Amazon Bedrock?' }],
		}),
	}),
)

const data = JSON.parse(new TextDecoder().decode(response.body))
console.log(data.content[0].text)
