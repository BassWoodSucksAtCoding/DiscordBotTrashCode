import discord
from discord import app_commands
from discord.ext import commands
from NeuralNetwork.model import Predictor
import asyncio

class nn(commands.GroupCog, group_name="nn", group_description="Commands related to the in-built neural network"):
    def __init__(self, bot):
        super().__init__()
        self.bot = bot
        self.predictor = Predictor()
        self.predictor.load_model()

    async def cog_load(self):
        pass

    
    ## Actual commands
    @app_commands.command(
        name="number",
        description="Attempts to recognise a number from an image.",
    )
    async def number(self, interaction: discord.Interaction, image: discord.Attachment):
        digit = await self.predictor.predict(image)
        await interaction.response.send_message(
            f"The digit is {digit}"
        )

    @app_commands.command(
        name="train",
        description="Trains the neural network connected to the bot.",
    )
    async def train(self, interaction: discord.Interaction):
        if interaction.user.guild_permissions.administrator:
            await interaction.response.defer()
            accuracy = await asyncio.to_thread(self.predictor.train_model)

            embed = discord.Embed(
                title="Training finished",
                description=f"{accuracy}",
                colour=discord.Colour.dark_red()
            )

            await interaction.followup.send(
                embed=embed
            )
        else:
            embed = discord.Embed(
                title="Missing permissions",
                description=f"You require the `Administrator` permission to use this command",
                colour=discord.Colour.dark_red()
            )

            await interaction.response.send_message(
                embed=embed,
                ephemeral=True
            )

async def setup(bot):
    await bot.add_cog(nn(bot))
